use std::collections::BTreeMap;
use std::error::Error;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::Connection;
use siftrun_core::{
    AUDIT_SUMMARY_SCHEMA_VERSION, ArtifactChangeKind, ArtifactEntry, ArtifactRef, AssetCacheRecord,
    AuditFinding, AuditSeverity, AuditSummary, AuditVerdict, CONFIG_SCHEMA_VERSION,
    ContainerRuntime, EarlyStopGuard, ErrorCode, ExecTargetSpec, ExperimentId, ExperimentStatus,
    ExperimentStore, ExtractedMetric, GpuPolicy, GuardGoal, LogStream, MAX_ARTIFACT_EXCERPT_BYTES,
    MetricQuery, MetricSpecialValue, NewExperiment, NewLogChunk, PaperChunkKind, PaperChunkRecord,
    PaperClaimRecord, PaperClaimStatus, PaperDocRecord, PaperSourceKind, ReproBookmark,
    ReproBookmarkKind, RunLineage, SQLITE_SCHEMA_VERSION, StatusTransition, WorkspaceId,
    WorkspaceRecord, sha256_hex,
};
use siftrun_store::{SqliteExperimentStore, escape_fts5_query, extract_search_terms};

struct TempDbGuard {
    dir: PathBuf,
    db_path: PathBuf,
}

impl TempDbGuard {
    fn new(label: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("siftrun_store_{label}_{pid}_{nanos}"));
        std::fs::create_dir_all(&dir)?;
        let db_path = dir.join("state.sqlite3");
        Ok(Self { dir, db_path })
    }
}

impl Drop for TempDbGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn sample_workspace(id: &str) -> Result<WorkspaceRecord, Box<dyn Error>> {
    Ok(WorkspaceRecord {
        workspace_id: WorkspaceId::new(id)?,
        root_path: "/workspace/demo".to_owned(),
        config_version: CONFIG_SCHEMA_VERSION,
        created_at_ms: 1_700_000_000_000,
        updated_at_ms: 1_700_000_000_000,
    })
}

fn sample_experiment(
    workspace_id: &str,
    exp_id: &str,
    idempotency_key: Option<&str>,
    created_at_ms: i64,
) -> Result<NewExperiment, Box<dyn Error>> {
    let mut env = BTreeMap::new();
    env.insert("PYTHONUNBUFFERED".to_owned(), "1".to_owned());
    Ok(NewExperiment {
        exp_id: ExperimentId::new(exp_id)?,
        workspace_id: WorkspaceId::new(workspace_id)?,
        name: format!("train-{exp_id}"),
        idempotency_key: idempotency_key.map(ToOwned::to_owned),
        command: vec!["python".to_owned(), "train.py".to_owned()],
        cwd_rel: "runs/exp".to_owned(),
        env,
        target: ExecTargetSpec::Local,
        timeout_secs: 600,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms,
    })
}

#[test]
fn bundled_sqlite_enables_fts5_and_migrates_to_v1_idempotently() -> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("migrate_v1")?;

    let first_store = SqliteExperimentStore::open(&temp.db_path)?;
    assert_eq!(first_store.schema_version()?, SQLITE_SCHEMA_VERSION);
    let ws = sample_workspace("ws_main")?;
    first_store.ensure_workspace(&ws)?;
    let created = first_store.create_experiment(&sample_experiment(
        "ws_main",
        "exp_persist",
        Some("idem_persist"),
        1000,
    )?)?;
    assert_eq!(created.status, ExperimentStatus::Queued);
    drop(first_store);

    let second_store = SqliteExperimentStore::open(&temp.db_path)?;
    assert_eq!(second_store.schema_version()?, SQLITE_SCHEMA_VERSION);
    let fetched = second_store
        .get_experiment(&ExperimentId::new("exp_persist")?)?
        .ok_or("expected persisted experiment across reopen")?;
    assert_eq!(fetched.exp_id, created.exp_id);
    drop(second_store);

    let raw_conn = Connection::open(&temp.db_path)?;
    let fts5_enabled: i64 = raw_conn.query_row(
        "SELECT sqlite_compileoption_used('ENABLE_FTS5');",
        [],
        |r| r.get(0),
    )?;
    assert_eq!(fts5_enabled, 1);

    let journal_mode: String = raw_conn.query_row("PRAGMA journal_mode;", [], |r| r.get(0))?;
    assert_eq!(journal_mode.to_ascii_lowercase(), "wal");

    let migration_rows: i64 = raw_conn.query_row(
        "SELECT COUNT(*) FROM schema_migrations WHERE version = 1;",
        [],
        |r| r.get(0),
    )?;
    assert_eq!(migration_rows, 1);

    for table in [
        "schema_migrations",
        "workspaces",
        "experiments",
        "experiment_events",
        "log_chunks",
        "log_chunks_fts",
        "metrics",
        "audit_records",
    ] {
        let count: i64 = raw_conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE name = ?1;",
            [table],
            |r| r.get(0),
        )?;
        assert_eq!(count, 1, "missing expected sqlite object {table}");
    }

    for trigger in ["log_chunks_ai", "log_chunks_ad", "log_chunks_au"] {
        let count: i64 = raw_conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger' AND name = ?1;",
            [trigger],
            |r| r.get(0),
        )?;
        assert_eq!(count, 1, "missing expected trigger {trigger}");
    }
    Ok(())
}

#[test]
fn higher_schema_version_fails_closed() -> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("future_schema")?;
    let raw_conn = Connection::open(&temp.db_path)?;
    let future_version = SQLITE_SCHEMA_VERSION + 1;
    raw_conn.execute_batch(&format!("PRAGMA user_version = {future_version};"))?;
    drop(raw_conn);

    let err = SqliteExperimentStore::open(&temp.db_path)
        .err()
        .ok_or("expected higher schema version to fail closed")?;
    assert_eq!(err.code(), ErrorCode::StorageFailure);
    assert!(err.to_string().contains(&future_version.to_string()));
    Ok(())
}

#[test]
fn idempotency_key_prevents_duplicate_experiments() -> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws1 = sample_workspace("ws_alpha")?;
    let ws2 = sample_workspace("ws_beta")?;
    store.ensure_workspace(&ws1)?;
    store.ensure_workspace(&ws2)?;

    let first = store.create_experiment(&sample_experiment(
        "ws_alpha",
        "exp_001",
        Some("submit-key-42"),
        1000,
    )?)?;
    let duplicate = store.create_experiment(&sample_experiment(
        "ws_alpha",
        "exp_002",
        Some("submit-key-42"),
        2000,
    )?)?;

    assert_eq!(duplicate.exp_id, first.exp_id);
    assert_eq!(duplicate.created_at_ms, first.created_at_ms);
    assert!(
        store
            .get_experiment(&ExperimentId::new("exp_002")?)?
            .is_none()
    );

    let found = store
        .find_by_idempotency_key(&ws1.workspace_id, "submit-key-42")?
        .ok_or("expected experiment by idempotency key")?;
    assert_eq!(found.exp_id, first.exp_id);

    let other_ws = store.create_experiment(&sample_experiment(
        "ws_beta",
        "exp_003",
        Some("submit-key-42"),
        3000,
    )?)?;
    assert_eq!(other_ws.exp_id.as_str(), "exp_003");

    let no_key_a =
        store.create_experiment(&sample_experiment("ws_alpha", "exp_004", None, 4000)?)?;
    let no_key_b =
        store.create_experiment(&sample_experiment("ws_alpha", "exp_005", None, 5000)?)?;
    assert_ne!(no_key_a.exp_id, no_key_b.exp_id);

    let listed = store.list_experiments(&ws1.workspace_id, 10)?;
    assert_eq!(listed.len(), 3);
    let counts = store.workspace_counts(&ws1.workspace_id)?;
    assert_eq!(counts.queued, 3);
    Ok(())
}

#[test]
fn illegal_status_transition_returns_invalid_state_transition() -> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_fsm")?;
    store.ensure_workspace(&ws)?;

    let exp = store.create_experiment(&sample_experiment("ws_fsm", "exp_fsm", None, 1000)?)?;

    let err_queued_to_succeeded = store
        .transition_status(&StatusTransition {
            exp_id: exp.exp_id.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Succeeded,
            reason: "skip running".to_owned(),
            exit_code: Some(0),
            os_pid: None,
            now_ms: 1100,
        })
        .err()
        .ok_or("expected Queued -> Succeeded to fail")?;
    assert_eq!(
        err_queued_to_succeeded.code(),
        ErrorCode::InvalidStateTransition
    );

    let err_stale_expected = store
        .transition_status(&StatusTransition {
            exp_id: exp.exp_id.clone(),
            expected_from: ExperimentStatus::Running,
            to_status: ExperimentStatus::Succeeded,
            reason: "stale lock".to_owned(),
            exit_code: Some(0),
            os_pid: None,
            now_ms: 1150,
        })
        .err()
        .ok_or("expected optimistic lock mismatch to fail")?;
    assert_eq!(err_stale_expected.code(), ErrorCode::InvalidStateTransition);

    let running = store.transition_status(&StatusTransition {
        exp_id: exp.exp_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Running,
        reason: "worker started".to_owned(),
        exit_code: None,
        os_pid: Some(4321),
        now_ms: 1200,
    })?;
    assert_eq!(running.status, ExperimentStatus::Running);
    assert_eq!(running.os_pid, Some(4321));
    assert_eq!(running.started_at_ms, Some(1200));
    assert_eq!(running.finished_at_ms, None);

    let succeeded = store.transition_status(&StatusTransition {
        exp_id: exp.exp_id.clone(),
        expected_from: ExperimentStatus::Running,
        to_status: ExperimentStatus::Succeeded,
        reason: "exit zero".to_owned(),
        exit_code: Some(0),
        os_pid: None,
        now_ms: 2200,
    })?;
    assert_eq!(succeeded.status, ExperimentStatus::Succeeded);
    assert_eq!(succeeded.exit_code, Some(0));
    assert_eq!(succeeded.os_pid, Some(4321));
    assert_eq!(succeeded.finished_at_ms, Some(2200));

    let err_terminal_to_failed = store
        .transition_status(&StatusTransition {
            exp_id: exp.exp_id.clone(),
            expected_from: ExperimentStatus::Succeeded,
            to_status: ExperimentStatus::Failed,
            reason: "mutate terminal".to_owned(),
            exit_code: Some(1),
            os_pid: None,
            now_ms: 2500,
        })
        .err()
        .ok_or("expected terminal Succeeded -> Failed to fail")?;
    assert_eq!(
        err_terminal_to_failed.code(),
        ErrorCode::InvalidStateTransition
    );

    let events = store.list_experiment_events(&exp.exp_id)?;
    assert_eq!(events.len(), 3);
    assert_eq!(events[0].seq, 1);
    assert_eq!(events[0].from_status, None);
    assert_eq!(events[0].to_status, ExperimentStatus::Queued);
    assert_eq!(events[1].seq, 2);
    assert_eq!(events[1].from_status, Some(ExperimentStatus::Queued));
    assert_eq!(events[1].to_status, ExperimentStatus::Running);
    assert_eq!(events[2].seq, 3);
    assert_eq!(events[2].from_status, Some(ExperimentStatus::Running));
    assert_eq!(events[2].to_status, ExperimentStatus::Succeeded);
    Ok(())
}

#[test]
fn fts5_search_finds_compacted_logs_and_escapes_malformed_queries() -> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_logs")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment("ws_logs", "exp_logs", None, 1000)?)?;
    let other_exp =
        store.create_experiment(&sample_experiment("ws_logs", "exp_other", None, 1001)?)?;

    let artifact = ArtifactRef::new("artifacts/exp_logs.raw.log")?;
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp.exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 1,
        raw_bytes: 2048,
        compacted_bytes: 120,
        raw_line_count: 50,
        compacted_line_count: 2,
        has_fatal_trace: false,
        content_text: "epoch=1 step=10 loss=0.412 checkpoint saved".to_owned(),
        artifact_ref: Some(artifact.clone()),
        created_at_ms: 1100,
    })?;
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp.exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 2,
        raw_bytes: 4096,
        compacted_bytes: 240,
        raw_line_count: 80,
        compacted_line_count: 4,
        has_fatal_trace: true,
        content_text: "RuntimeError: CUDA out of memory at \"layer_3\" (alloc 16GiB)".to_owned(),
        artifact_ref: Some(artifact.clone()),
        created_at_ms: 1200,
    })?;
    store.append_log_chunk(&NewLogChunk {
        exp_id: other_exp.exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: 512,
        compacted_bytes: 64,
        raw_line_count: 10,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: "CUDA out of memory in other experiment".to_owned(),
        artifact_ref: None,
        created_at_ms: 1250,
    })?;

    let hits = store.search_logs_fts(&exp.exp_id, "CUDA out of memory", None, None, 10)?;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].seq, 2);
    assert_eq!(hits[0].stream, LogStream::Stderr);
    assert!(hits[0].has_fatal_trace);

    let quoted_hits = store.search_logs_fts(&exp.exp_id, "\"layer_3\"", None, None, 10)?;
    assert_eq!(quoted_hits.len(), 1);
    assert_eq!(quoted_hits[0].seq, 2);

    let stdout_only = store.search_logs_fts(
        &exp.exp_id,
        "CUDA out of memory",
        Some(LogStream::Stdout),
        None,
        10,
    )?;
    assert!(stdout_only.is_empty());

    let after_cursor =
        store.search_logs_fts(&exp.exp_id, "CUDA out of memory", None, Some(2), 10)?;
    assert!(after_cursor.is_empty());

    let malformed_queries = [
        "",
        "   ",
        "\"unclosed quote",
        "\"\"\"",
        "CUDA AND OR NOT NEAR/3 ((",
        "exp_id:exp_other",
        "***",
        "---",
        "loss=NaN \0 trailing",
        "foo:bar ^baz *qux",
    ];
    for malformed in malformed_queries {
        let res = store.search_logs_fts(&exp.exp_id, malformed, None, None, 10)?;
        assert!(res.len() <= 2);
    }

    assert_eq!(escape_fts5_query("   "), None);
    assert_eq!(escape_fts5_query("***"), None);
    assert_eq!(
        escape_fts5_query("a \"b\" c"),
        Some("\"a\" AND \"b\" AND \"c\"".to_owned())
    );
    assert_eq!(
        escape_fts5_query("\"a \"\"b\"\" c\""),
        Some("\"a \"\"b\"\" c\"".to_owned())
    );

    let stats = store.log_compression_stats(&exp.exp_id)?;
    assert_eq!(stats.raw_bytes, 6144);
    assert_eq!(stats.compacted_bytes, 360);
    assert!(stats.has_fatal_trace);
    assert!(stats.compression_ratio > 0.9);
    Ok(())
}

#[test]
fn metrics_roundtrip_preserves_finite_nan_and_infinity_anomalies() -> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_metrics")?;
    store.ensure_workspace(&ws)?;
    let exp =
        store.create_experiment(&sample_experiment("ws_metrics", "exp_metrics", None, 1000)?)?;

    let metrics = vec![
        ExtractedMetric::from_f64("loss", Some(10), Some(1), 0.425, None, false),
        ExtractedMetric::from_f64("loss", Some(20), Some(1), f64::NAN, None, false),
        ExtractedMetric::from_f64("grad_norm", Some(20), Some(1), f64::INFINITY, None, false),
        ExtractedMetric::from_f64(
            "score",
            Some(20),
            Some(1),
            f64::NEG_INFINITY,
            Some("pts".to_owned()),
            false,
        ),
        ExtractedMetric {
            name: "raw_nan".to_owned(),
            step: Some(30),
            epoch: Some(2),
            value_f64: Some(f64::NAN),
            special_value: None,
            unit: None,
            is_anomaly: false,
        },
    ];

    store.record_metrics(&exp.exp_id, 5, 2000, &metrics)?;

    let all = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id.clone(),
        names: None,
        limit: 20,
    })?;
    assert_eq!(all.len(), 5);

    assert_eq!(all[0].name, "loss");
    assert_eq!(all[0].value_f64, Some(0.425));
    assert_eq!(all[0].special_value, None);
    assert!(!all[0].is_anomaly);
    assert_eq!(all[0].source_seq, 5);

    assert_eq!(all[1].name, "loss");
    assert_eq!(all[1].value_f64, None);
    assert_eq!(all[1].special_value, Some(MetricSpecialValue::Nan));
    assert!(all[1].is_anomaly);

    assert_eq!(all[2].name, "grad_norm");
    assert_eq!(all[2].value_f64, None);
    assert_eq!(all[2].special_value, Some(MetricSpecialValue::PosInf));
    assert!(all[2].is_anomaly);

    assert_eq!(all[3].name, "score");
    assert_eq!(all[3].value_f64, None);
    assert_eq!(all[3].special_value, Some(MetricSpecialValue::NegInf));
    assert_eq!(all[3].unit.as_deref(), Some("pts"));
    assert!(all[3].is_anomaly);

    assert_eq!(all[4].name, "raw_nan");
    assert_eq!(all[4].value_f64, None);
    assert_eq!(all[4].special_value, Some(MetricSpecialValue::Nan));
    assert!(all[4].is_anomaly);

    let filtered = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id.clone(),
        names: Some(vec!["loss".to_owned(), "score".to_owned()]),
        limit: 10,
    })?;
    assert_eq!(filtered.len(), 3);
    assert!(
        filtered
            .iter()
            .all(|m| m.name == "loss" || m.name == "score")
    );
    Ok(())
}

#[test]
fn stale_running_experiments_transition_to_orphaned_with_event_trail() -> Result<(), Box<dyn Error>>
{
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_orphan")?;
    store.ensure_workspace(&ws)?;

    let queued =
        store.create_experiment(&sample_experiment("ws_orphan", "exp_queued", None, 1000)?)?;
    let running_a =
        store.create_experiment(&sample_experiment("ws_orphan", "exp_run_a", None, 1010)?)?;
    let running_b =
        store.create_experiment(&sample_experiment("ws_orphan", "exp_run_b", None, 1020)?)?;
    let done = store.create_experiment(&sample_experiment("ws_orphan", "exp_done", None, 1030)?)?;

    for id in [&running_a.exp_id, &running_b.exp_id, &done.exp_id] {
        store.transition_status(&StatusTransition {
            exp_id: id.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Running,
            reason: "started".to_owned(),
            exit_code: None,
            os_pid: Some(9001),
            now_ms: 1100,
        })?;
    }
    store.transition_status(&StatusTransition {
        exp_id: done.exp_id.clone(),
        expected_from: ExperimentStatus::Running,
        to_status: ExperimentStatus::Succeeded,
        reason: "finished".to_owned(),
        exit_code: Some(0),
        os_pid: None,
        now_ms: 1200,
    })?;

    let recovered = store.mark_stale_running_as_orphaned(
        &ws.workspace_id,
        None,
        "startup crash recovery",
        2000,
    )?;
    assert_eq!(
        recovered,
        vec![running_a.exp_id.clone(), running_b.exp_id.clone()]
    );

    let queued_after = store
        .get_experiment(&queued.exp_id)?
        .ok_or("missing queued exp")?;
    assert_eq!(queued_after.status, ExperimentStatus::Queued);

    let done_after = store
        .get_experiment(&done.exp_id)?
        .ok_or("missing done exp")?;
    assert_eq!(done_after.status, ExperimentStatus::Succeeded);

    for orphan_id in [&running_a.exp_id, &running_b.exp_id] {
        let rec = store
            .get_experiment(orphan_id)?
            .ok_or("missing orphaned exp")?;
        assert_eq!(rec.status, ExperimentStatus::Orphaned);
        assert_eq!(rec.recovery_count, 1);
        assert_eq!(rec.finished_at_ms, Some(2000));
        assert_eq!(rec.updated_at_ms, 2000);

        let events = store.list_experiment_events(orphan_id)?;
        assert_eq!(events.len(), 3);
        assert_eq!(events[2].seq, 3);
        assert_eq!(events[2].from_status, Some(ExperimentStatus::Running));
        assert_eq!(events[2].to_status, ExperimentStatus::Orphaned);
        assert_eq!(events[2].reason, "startup crash recovery");
        assert_eq!(events[2].created_at_ms, 2000);
    }

    let second_pass =
        store.mark_stale_running_as_orphaned(&ws.workspace_id, None, "second pass", 2100)?;
    assert!(second_pass.is_empty());

    let counts = store.workspace_counts(&ws.workspace_id)?;
    assert_eq!(counts.queued, 1);
    assert_eq!(counts.running, 0);
    assert_eq!(counts.succeeded, 1);
    assert_eq!(counts.orphaned, 2);
    Ok(())
}

#[test]
fn audit_records_pid_updates_and_log_tail_pagination_work_correctly() -> Result<(), Box<dyn Error>>
{
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_misc")?;
    store.ensure_workspace(&ws)?;

    let mut ssh_exp = sample_experiment("ws_misc", "exp_ssh", None, 1000)?;
    ssh_exp.target = ExecTargetSpec::Ssh {
        profile: "gpu_cluster_01".to_owned(),
    };
    let created = store.create_experiment(&ssh_exp)?;
    assert_eq!(
        created.target,
        ExecTargetSpec::Ssh {
            profile: "gpu_cluster_01".to_owned(),
        }
    );

    store.set_experiment_pid(&created.exp_id, 7777, 1050)?;
    let reloaded = store
        .get_experiment(&created.exp_id)?
        .ok_or("missing ssh experiment")?;
    assert_eq!(reloaded.os_pid, Some(7777));
    assert_eq!(reloaded.updated_at_ms, 1050);

    let missing_pid = store.set_experiment_pid(&ExperimentId::new("exp_missing")?, 1, 1050);
    assert_eq!(
        missing_pid.err().map(|e| e.code()),
        Some(ErrorCode::NotFound)
    );

    for seq in 1..=5u64 {
        store.append_log_chunk(&NewLogChunk {
            exp_id: created.exp_id.clone(),
            stream: if seq % 2 == 0 {
                LogStream::Stderr
            } else {
                LogStream::Stdout
            },
            seq,
            raw_bytes: 100,
            compacted_bytes: 25,
            raw_line_count: 5,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: format!("line seq {seq}"),
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    let head = store.list_log_chunks(&created.exp_id, None, Some(1), 2, false)?;
    assert_eq!(head.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![2, 3]);

    let tail = store.list_log_chunks(&created.exp_id, None, None, 2, true)?;
    assert_eq!(tail.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![4, 5]);

    assert!(store.get_latest_audit(&created.exp_id)?.is_none());

    let older_audit = AuditSummary {
        schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
        auditor_id: "stub".to_owned(),
        auditor_version: Some("0.1".to_owned()),
        verdict: AuditVerdict::Warn,
        findings_total: 1,
        findings: vec![AuditFinding {
            rule_id: "R01".to_owned(),
            severity: AuditSeverity::Warning,
            location: Some("train.py:12".to_owned()),
            summary: "missing seed".to_owned(),
        }],
        degraded_reason: None,
        duration_ms: 15,
    };
    let newer_audit = AuditSummary {
        schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
        auditor_id: "stub".to_owned(),
        auditor_version: Some("0.1".to_owned()),
        verdict: AuditVerdict::Pass,
        findings_total: 0,
        findings: Vec::new(),
        degraded_reason: None,
        duration_ms: 9,
    };

    store.record_audit(&created.exp_id, &older_audit, 1500)?;
    store.record_audit(&created.exp_id, &newer_audit, 1600)?;

    let latest = store
        .get_latest_audit(&created.exp_id)?
        .ok_or("expected latest audit summary")?;
    assert_eq!(latest, newer_audit);
    Ok(())
}

#[test]
fn targeted_orphan_recovery_retry_parent_link_and_validation_edge_cases()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_edges")?;
    store.ensure_workspace(&ws)?;

    let mut bad_cmd = sample_experiment("ws_edges", "exp_bad_cmd", None, 1000)?;
    bad_cmd.command.clear();
    assert_eq!(
        store.create_experiment(&bad_cmd).err().map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );

    let mut bad_cwd = sample_experiment("ws_edges", "exp_bad_cwd", None, 1000)?;
    bad_cwd.cwd_rel = "../../outside".to_owned();
    assert_eq!(
        store.create_experiment(&bad_cwd).err().map(|e| e.code()),
        Some(ErrorCode::PathTraversalDenied)
    );

    let run_1 = store.create_experiment(&sample_experiment("ws_edges", "exp_r1", None, 1000)?)?;
    let run_2 = store.create_experiment(&sample_experiment("ws_edges", "exp_r2", None, 1001)?)?;
    for id in [&run_1.exp_id, &run_2.exp_id] {
        store.transition_status(&StatusTransition {
            exp_id: id.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Running,
            reason: "launch".to_owned(),
            exit_code: None,
            os_pid: Some(1234),
            now_ms: 1100,
        })?;
    }

    let targeted = store.mark_stale_running_as_orphaned(
        &ws.workspace_id,
        Some(&run_1.exp_id),
        "targeted recovery",
        1500,
    )?;
    assert_eq!(targeted, vec![run_1.exp_id.clone()]);
    assert_eq!(
        store
            .get_experiment(&run_2.exp_id)?
            .ok_or("missing exp_r2")?
            .status,
        ExperimentStatus::Running
    );

    let mut retry_exp = sample_experiment("ws_edges", "exp_r1_retry", None, 1600)?;
    retry_exp.attempt_number = 2;
    retry_exp.parent_exp_id = Some(run_1.exp_id.clone());
    let retry_rec = store.create_experiment(&retry_exp)?;
    assert_eq!(retry_rec.attempt_number, 2);
    assert_eq!(retry_rec.parent_exp_id, Some(run_1.exp_id.clone()));

    let invalid_metric_both = ExtractedMetric {
        name: "bad".to_owned(),
        step: Some(1),
        epoch: None,
        value_f64: Some(1.0),
        special_value: Some(MetricSpecialValue::Nan),
        unit: None,
        is_anomaly: true,
    };
    assert_eq!(
        store
            .record_metrics(&run_1.exp_id, 1, 1700, &[invalid_metric_both])
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );

    let invalid_metric_neither = ExtractedMetric {
        name: "bad".to_owned(),
        step: Some(1),
        epoch: None,
        value_f64: None,
        special_value: None,
        unit: None,
        is_anomaly: false,
    };
    assert_eq!(
        store
            .record_metrics(&run_1.exp_id, 1, 1700, &[invalid_metric_neither])
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );

    let empty_filter = store.query_metrics(&MetricQuery {
        exp_id: run_1.exp_id.clone(),
        names: Some(Vec::new()),
        limit: 10,
    })?;
    assert!(empty_filter.is_empty());

    let zero_limit_logs = store.list_log_chunks(&run_1.exp_id, None, None, 0, false)?;
    assert!(zero_limit_logs.is_empty());
    let zero_limit_exps = store.list_experiments(&ws.workspace_id, 0)?;
    assert!(zero_limit_exps.is_empty());
    Ok(())
}

#[test]
fn store_is_thread_safe_and_fts_triggers_survive_update_and_delete() -> Result<(), Box<dyn Error>> {
    use std::sync::Arc;
    use std::thread;

    let temp = TempDbGuard::new("threads_and_triggers")?;
    let store = Arc::new(SqliteExperimentStore::open(&temp.db_path)?);
    let ws = sample_workspace("ws_concurrent")?;
    store.ensure_workspace(&ws)?;

    let mut handles = Vec::new();
    for idx in 0..4u32 {
        let store_ref = Arc::clone(&store);
        handles.push(thread::spawn(move || -> Result<(), String> {
            let exp = sample_experiment(
                "ws_concurrent",
                &format!("exp_t{idx}"),
                Some(&format!("idem_t{idx}")),
                1000 + i64::from(idx),
            )
            .map_err(|e| e.to_string())?;
            store_ref
                .create_experiment(&exp)
                .map_err(|e| e.to_string())?;
            store_ref
                .append_log_chunk(&NewLogChunk {
                    exp_id: exp.exp_id,
                    stream: LogStream::Stdout,
                    seq: 1,
                    raw_bytes: 64,
                    compacted_bytes: 32,
                    raw_line_count: 2,
                    compacted_line_count: 1,
                    has_fatal_trace: false,
                    content_text: format!("thread_token_{idx} converged"),
                    artifact_ref: None,
                    created_at_ms: 2000 + i64::from(idx),
                })
                .map_err(|e| e.to_string())?;
            Ok(())
        }));
    }

    for handle in handles {
        let joined = handle
            .join()
            .map_err(|_| "worker thread panicked during store concurrency test")?;
        joined.map_err(|msg| format!("worker thread error: {msg}"))?;
    }

    let counts = store.workspace_counts(&ws.workspace_id)?;
    assert_eq!(counts.queued, 4);
    drop(store);

    let raw = Connection::open(&temp.db_path)?;
    raw.execute_batch("PRAGMA foreign_keys = ON;")?;
    raw.execute(
        "UPDATE log_chunks SET content_text = 'updated_unique_marker' WHERE exp_id = 'exp_t0';",
        [],
    )?;
    let hits_after_update: i64 = raw.query_row(
        "SELECT COUNT(*) FROM log_chunks_fts WHERE log_chunks_fts MATCH '\"updated_unique_marker\"';",
        [],
        |r| r.get(0),
    )?;
    assert_eq!(hits_after_update, 1);

    raw.execute("DELETE FROM experiments WHERE exp_id = 'exp_t0';", [])?;
    let hits_after_delete: i64 = raw.query_row(
        "SELECT COUNT(*) FROM log_chunks_fts WHERE log_chunks_fts MATCH '\"updated_unique_marker\"';",
        [],
        |r| r.get(0),
    )?;
    assert_eq!(hits_after_delete, 0);
    Ok(())
}

#[test]
fn fts5_multiword_and_quoted_phrase_and_operator_literal_queries() -> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_fts_multi")?;
    store.ensure_workspace(&ws)?;
    let exp =
        store.create_experiment(&sample_experiment("ws_fts_multi", "exp_fts", None, 1000)?)?;

    let chunks = [
        (
            1u64,
            LogStream::Stderr,
            "[rank0] NCCL watchdog detected communicator timeout after 600s",
        ),
        (
            2u64,
            LogStream::Stdout,
            "[step=42] metric train/loss diverged to NaN during backward pass",
        ),
        (
            3u64,
            LogStream::Stderr,
            "torch.cuda.OutOfMemoryError: CUDA out of memory at layer-3 /mnt/runs/exp-1",
        ),
        (
            4u64,
            LogStream::Stdout,
            "CUDA memory ran out of budget before checkpoint write",
        ),
        (
            5u64,
            LogStream::Stdout,
            "guard condition NOT met OR threshold NEAR limit with col:val",
        ),
        (
            6u64,
            LogStream::Stdout,
            "NCCL initialized cleanly on 8 GPUs without issues",
        ),
    ];

    for (seq, stream, text) in chunks {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: seq == 3,
            content_text: text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    let nccl_hits = store.search_logs_fts(&exp.exp_id, "NCCL timeout", None, None, 10)?;
    assert_eq!(nccl_hits.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![1]);

    let nan_hits = store.search_logs_fts(&exp.exp_id, "train/loss NaN", None, None, 10)?;
    assert_eq!(nan_hits.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![2]);

    let oom_hits = store.search_logs_fts(&exp.exp_id, "OutOfMemoryError", None, None, 10)?;
    assert_eq!(oom_hits.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![3]);

    let path_hyphen_hits =
        store.search_logs_fts(&exp.exp_id, "layer-3 /mnt/runs/exp-1", None, None, 10)?;
    assert_eq!(
        path_hyphen_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![3]
    );

    let exact_phrase_hits =
        store.search_logs_fts(&exp.exp_id, "\"CUDA out of memory\"", None, None, 10)?;
    assert_eq!(
        exact_phrase_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![3]
    );

    let unquoted_multi_hits =
        store.search_logs_fts(&exp.exp_id, "CUDA out of memory", None, None, 10)?;
    assert_eq!(
        unquoted_multi_hits
            .iter()
            .map(|c| c.seq)
            .collect::<Vec<_>>(),
        vec![3, 4]
    );

    let operator_literal_hits =
        store.search_logs_fts(&exp.exp_id, "NOT OR NEAR col:val", None, None, 10)?;
    assert_eq!(
        operator_literal_hits
            .iter()
            .map(|c| c.seq)
            .collect::<Vec<_>>(),
        vec![5]
    );

    let unclosed_phrase_hits =
        store.search_logs_fts(&exp.exp_id, "\"CUDA out of memory", None, None, 10)?;
    assert_eq!(
        unclosed_phrase_hits
            .iter()
            .map(|c| c.seq)
            .collect::<Vec<_>>(),
        vec![3]
    );

    for empty_or_punct in ["", "   ", "***", "---", "\"\"\"", "()"] {
        let hits = store.search_logs_fts(&exp.exp_id, empty_or_punct, None, None, 10)?;
        assert!(hits.is_empty());
    }

    Ok(())
}

fn wal_file_path(db_path: &Path) -> PathBuf {
    let mut os = OsString::from(db_path.as_os_str());
    os.push("-wal");
    PathBuf::from(os)
}

fn wal_file_size(wal_path: &Path) -> u64 {
    std::fs::metadata(wal_path).map(|m| m.len()).unwrap_or(0)
}

#[test]
fn hybrid_search_matches_camelcase_substrings_and_deduplicates_with_pagination()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_hybrid")?;
    store.ensure_workspace(&ws)?;
    let exp =
        store.create_experiment(&sample_experiment("ws_hybrid", "exp_hybrid", None, 1000)?)?;
    let other_exp =
        store.create_experiment(&sample_experiment("ws_hybrid", "exp_isolated", None, 1001)?)?;

    let chunks = [
        (
            1u64,
            LogStream::Stderr,
            "[rank0] ProcessGroupNCCL watchdog caught communicator timeout after 600s",
        ),
        (
            2u64,
            LogStream::Stderr,
            "torch.cuda.OutOfMemoryError: CUDA tried to allocate 24.00 GiB",
        ),
        (
            3u64,
            LogStream::Stderr,
            "RuntimeError: DataLoaderWorker (pid 8812) exited unexpectedly with signal 9",
        ),
        (
            4u64,
            LogStream::Stdout,
            "[rank1] NCCL watchdog reported allreduce timeout on ring 0",
        ),
        (
            5u64,
            LogStream::Stdout,
            "[step=99] metric train/loss spiked to NaN after grad clip",
        ),
        (
            6u64,
            LogStream::Stdout,
            "[rank2] ProcessGroupNCCL initialized cleanly with 8 GPUs",
        ),
        (
            7u64,
            LogStream::Stderr,
            "[rank3] ProcessGroupNCCL collective timeout waiting for rank 7",
        ),
    ];

    for (seq, stream, text) in chunks {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: seq <= 3,
            content_text: text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    store.append_log_chunk(&NewLogChunk {
        exp_id: other_exp.exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: 64,
        compacted_bytes: 64,
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: "ProcessGroupNCCL timeout OutOfMemoryError DataLoaderWorker".to_owned(),
        artifact_ref: None,
        created_at_ms: 2000,
    })?;

    assert_eq!(
        extract_search_terms("NCCL timeout"),
        vec!["NCCL".to_owned(), "timeout".to_owned()]
    );

    let nccl_hits = store.search_logs_fts(&exp.exp_id, "NCCL timeout", None, None, 10)?;
    assert_eq!(
        nccl_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![1, 4, 7]
    );
    assert!(nccl_hits.iter().all(|c| c.exp_id == exp.exp_id));

    let nccl_stderr = store.search_logs_fts(
        &exp.exp_id,
        "NCCL timeout",
        Some(LogStream::Stderr),
        None,
        10,
    )?;
    assert_eq!(
        nccl_stderr.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![1, 7]
    );

    let nccl_stdout = store.search_logs_fts(
        &exp.exp_id,
        "NCCL timeout",
        Some(LogStream::Stdout),
        None,
        10,
    )?;
    assert_eq!(
        nccl_stdout.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![4]
    );

    let page1 = store.search_logs_fts(&exp.exp_id, "NCCL timeout", None, None, 2)?;
    assert_eq!(page1.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![1, 4]);

    let page2 = store.search_logs_fts(&exp.exp_id, "NCCL timeout", None, Some(4), 2)?;
    assert_eq!(page2.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![7]);

    let page3 = store.search_logs_fts(&exp.exp_id, "NCCL timeout", None, Some(7), 2)?;
    assert!(page3.is_empty());

    let oom_hits = store.search_logs_fts(&exp.exp_id, "OutOfMemory", None, None, 10)?;
    assert_eq!(oom_hits.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![2]);

    let oom_lower = store.search_logs_fts(&exp.exp_id, "outofmemory", None, None, 10)?;
    assert_eq!(oom_lower.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![2]);

    let loader_hits = store.search_logs_fts(&exp.exp_id, "DataLoader", None, None, 10)?;
    assert_eq!(
        loader_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![3]
    );

    let nan_hits = store.search_logs_fts(&exp.exp_id, "train/loss NaN", None, None, 10)?;
    assert_eq!(nan_hits.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![5]);

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp.exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 8,
        raw_bytes: 64,
        compacted_bytes: 64,
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: false,
        content_text: "ProcessGroupNCCL heartbeat timeout on stdout".to_owned(),
        artifact_ref: None,
        created_at_ms: 1008,
    })?;
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp.exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 8,
        raw_bytes: 64,
        compacted_bytes: 64,
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: "NCCL heartbeat timeout on stderr".to_owned(),
        artifact_ref: None,
        created_at_ms: 1008,
    })?;

    let dual_stream_hits = store.search_logs_fts(&exp.exp_id, "NCCL timeout", None, Some(7), 10)?;
    assert_eq!(dual_stream_hits.len(), 2);
    assert_eq!(dual_stream_hits[0].seq, 8);
    assert_eq!(dual_stream_hits[1].seq, 8);
    assert_ne!(dual_stream_hits[0].chunk_id, dual_stream_hits[1].chunk_id);
    assert_eq!(dual_stream_hits[0].stream, LogStream::Stdout);
    assert_eq!(dual_stream_hits[1].stream, LogStream::Stderr);

    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn terminal_status_transition_and_orphan_recovery_truncate_wal() -> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("wal_truncate")?;
    let wal_path = wal_file_path(&temp.db_path);
    let store = SqliteExperimentStore::open(&temp.db_path)?;
    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);

    let ws = sample_workspace("ws_wal")?;
    store.ensure_workspace(&ws)?;

    let exp_ok = store.create_experiment(&sample_experiment("ws_wal", "exp_ok", None, 1000)?)?;
    store.transition_status(&StatusTransition {
        exp_id: exp_ok.exp_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Running,
        reason: "start".to_owned(),
        exit_code: None,
        os_pid: Some(1001),
        now_ms: 1010,
    })?;

    let payload = "epoch=1 step=100 loss=0.314159 ".repeat(110);
    for seq in 1..=120u64 {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_ok.exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: payload.len() * 4,
            compacted_bytes: payload.len(),
            raw_line_count: 10,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: format!("seq={seq} {payload}"),
            artifact_ref: None,
            created_at_ms: 1010 + seq as i64,
        })?;
    }

    let wal_before_terminal = wal_file_size(&wal_path);
    assert!(
        wal_before_terminal > 128 * 1024,
        "expected WAL to grow before terminal transition, got {wal_before_terminal} bytes"
    );

    let finished = store.transition_status(&StatusTransition {
        exp_id: exp_ok.exp_id.clone(),
        expected_from: ExperimentStatus::Running,
        to_status: ExperimentStatus::Succeeded,
        reason: "completed".to_owned(),
        exit_code: Some(0),
        os_pid: None,
        now_ms: 2000,
    })?;
    assert_eq!(finished.status, ExperimentStatus::Succeeded);

    let wal_after_terminal = wal_file_size(&wal_path);
    assert_eq!(
        wal_after_terminal, 0,
        "expected WAL truncation after terminal transition, before={wal_before_terminal} after={wal_after_terminal}"
    );

    let exp_orphan =
        store.create_experiment(&sample_experiment("ws_wal", "exp_orphan", None, 2100)?)?;
    store.transition_status(&StatusTransition {
        exp_id: exp_orphan.exp_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Running,
        reason: "start".to_owned(),
        exit_code: None,
        os_pid: Some(1002),
        now_ms: 2110,
    })?;
    for seq in 1..=120u64 {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_orphan.exp_id.clone(),
            stream: LogStream::Stderr,
            seq,
            raw_bytes: payload.len() * 4,
            compacted_bytes: payload.len(),
            raw_line_count: 10,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: format!("orphan_seq={seq} {payload}"),
            artifact_ref: None,
            created_at_ms: 2110 + seq as i64,
        })?;
    }

    let wal_before_orphan = wal_file_size(&wal_path);
    assert!(
        wal_before_orphan > 128 * 1024,
        "expected WAL to grow before orphan recovery, got {wal_before_orphan} bytes"
    );

    let recovered = store.mark_stale_running_as_orphaned(
        &ws.workspace_id,
        Some(&exp_orphan.exp_id),
        "crash recovery",
        3000,
    )?;
    assert_eq!(recovered, vec![exp_orphan.exp_id.clone()]);

    let wal_after_orphan = wal_file_size(&wal_path);
    assert_eq!(
        wal_after_orphan, 0,
        "expected WAL truncation after orphan recovery, before={wal_before_orphan} after={wal_after_orphan}"
    );

    let exp_busy =
        store.create_experiment(&sample_experiment("ws_wal", "exp_busy", None, 3100)?)?;
    store.transition_status(&StatusTransition {
        exp_id: exp_busy.exp_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Running,
        reason: "start".to_owned(),
        exit_code: None,
        os_pid: Some(1003),
        now_ms: 3110,
    })?;
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_busy.exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: 128,
        compacted_bytes: 64,
        raw_line_count: 2,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: "fatal failure".to_owned(),
        artifact_ref: None,
        created_at_ms: 3120,
    })?;

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let reader_path = temp.db_path.clone();
    let reader_thread = std::thread::spawn(move || -> Result<(), String> {
        let reader = Connection::open(&reader_path).map_err(|e| e.to_string())?;
        reader
            .execute_batch("BEGIN DEFERRED; SELECT COUNT(*) FROM experiments;")
            .map_err(|e| e.to_string())?;
        let _ = ready_tx.send(());
        std::thread::sleep(std::time::Duration::from_millis(80));
        reader
            .execute_batch("ROLLBACK;")
            .map_err(|e| e.to_string())?;
        Ok(())
    });

    ready_rx
        .recv()
        .map_err(|e| format!("failed to sync concurrent WAL reader: {e}"))?;

    let failed = store.transition_status(&StatusTransition {
        exp_id: exp_busy.exp_id.clone(),
        expected_from: ExperimentStatus::Running,
        to_status: ExperimentStatus::Failed,
        reason: "exit non-zero".to_owned(),
        exit_code: Some(1),
        os_pid: None,
        now_ms: 3200,
    })?;
    assert_eq!(failed.status, ExperimentStatus::Failed);

    let reader_result = reader_thread
        .join()
        .map_err(|_| "concurrent WAL reader thread panicked")?;
    reader_result.map_err(|msg| format!("concurrent WAL reader error: {msg}"))?;

    let reloaded = store
        .get_experiment(&exp_busy.exp_id)?
        .ok_or("missing failed experiment")?;
    assert_eq!(reloaded.status, ExperimentStatus::Failed);
    Ok(())
}

#[test]
fn pushdown_search_200_chunks_achieves_low_latency_and_exact_recall() -> Result<(), Box<dyn Error>>
{
    use std::collections::HashSet;
    use std::time::Instant;

    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_200_chunks")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_200_chunks",
        "exp_200_chunks",
        None,
        1000,
    )?)?;

    let noise_body = "epoch=1 step=100 train_loss=0.4123 grad_norm=1.02 lr=0.0003 latency=1.2ms cache_hit=0.99\n"
        .repeat(32);

    for seq in 1..=200u64 {
        let (stream, content_text, has_fatal_trace) = match seq {
            15 => (
                LogStream::Stderr,
                format!(
                    "{noise_body}[rank0] ProcessGroupNCCL watchdog detected communicator timeout at step 15"
                ),
                true,
            ),
            40 => (
                LogStream::Stderr,
                format!(
                    "{noise_body}torch.cuda.OutOfMemoryError: tried to allocate 24.00 GiB on cuda:0"
                ),
                true,
            ),
            65 => (
                LogStream::Stdout,
                format!("{noise_body}[rank1] NCCL ring0 allreduce timeout after 600s"),
                false,
            ),
            90 => (
                LogStream::Stderr,
                format!("{noise_body}RuntimeError: DataLoaderWorker pid=7712 killed by signal 9"),
                true,
            ),
            115 => (
                LogStream::Stderr,
                format!(
                    "{noise_body}[rank2] ProcessGroupNCCL collective timeout waiting on rank 7"
                ),
                true,
            ),
            140 => (
                LogStream::Stdout,
                format!("{noise_body}[rank3] NCCL watchdog reported communicator timeout"),
                false,
            ),
            175 => (
                LogStream::Stderr,
                format!("{noise_body}[rank4] ProcessGroupNCCL barrier timeout during eval"),
                true,
            ),
            190 => (
                LogStream::Stderr,
                format!("{noise_body}RuntimeError: CUDA out of memory at layer_12"),
                true,
            ),
            _ => (
                LogStream::Stdout,
                format!("chunk_seq={seq} {noise_body}"),
                false,
            ),
        };
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream,
            seq,
            raw_bytes: content_text.len() * 2,
            compacted_bytes: content_text.len(),
            raw_line_count: 64,
            compacted_line_count: 33,
            has_fatal_trace,
            content_text,
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    let fast_path_hits = store.search_logs_fts(&exp.exp_id, "train_loss", None, None, 5)?;
    assert_eq!(
        fast_path_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5]
    );

    let top3_mixed = store.search_logs_fts(&exp.exp_id, "NCCL timeout", None, None, 3)?;
    assert_eq!(
        top3_mixed.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![15, 65, 115]
    );

    let all_nccl = store.search_logs_fts(&exp.exp_id, "NCCL timeout", None, None, 10)?;
    assert_eq!(
        all_nccl.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![15, 65, 115, 140, 175]
    );
    let unique_ids: HashSet<i64> = all_nccl.iter().map(|c| c.chunk_id).collect();
    assert_eq!(unique_ids.len(), all_nccl.len());

    let stderr_after = store.search_logs_fts(
        &exp.exp_id,
        "NCCL timeout",
        Some(LogStream::Stderr),
        Some(15),
        10,
    )?;
    assert_eq!(
        stderr_after.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![115, 175]
    );

    let oom_hits = store.search_logs_fts(&exp.exp_id, "OutOfMemory", None, None, 5)?;
    assert_eq!(oom_hits.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![40]);

    let loader_hits = store.search_logs_fts(&exp.exp_id, "DataLoader", None, None, 5)?;
    assert_eq!(
        loader_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![90]
    );

    let mut oom_latencies_us = Vec::with_capacity(25);
    for _ in 0..25 {
        let started = Instant::now();
        let hits = store.search_logs_fts(&exp.exp_id, "OutOfMemory", None, None, 5)?;
        oom_latencies_us.push(started.elapsed().as_micros());
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].seq, 40);
    }
    oom_latencies_us.sort_unstable();
    let oom_p99_us = oom_latencies_us
        .get(24)
        .copied()
        .ok_or("missing oom latency sample")?;
    assert!(
        oom_p99_us < 50_000,
        "expected 200-chunk CamelCase fallback p99 < 50ms, got {oom_p99_us}us"
    );

    let unquoted_cuda = store.search_logs_fts(&exp.exp_id, "CUDA out of memory", None, None, 5)?;
    assert_eq!(
        unquoted_cuda.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![40, 190]
    );

    let mut partial_fts_latencies_us = Vec::with_capacity(25);
    for _ in 0..25 {
        let started = Instant::now();
        let hits = store.search_logs_fts(&exp.exp_id, "\"CUDA out of memory\"", None, None, 5)?;
        partial_fts_latencies_us.push(started.elapsed().as_micros());
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].seq, 190);
    }
    partial_fts_latencies_us.sort_unstable();
    let partial_fts_p99_us = partial_fts_latencies_us
        .get(24)
        .copied()
        .ok_or("missing partial fts latency sample")?;
    assert!(
        partial_fts_p99_us < 50_000,
        "expected 200-chunk partial-FTS fallback p99 < 50ms, got {partial_fts_p99_us}us"
    );

    let mut fast_latencies_us = Vec::with_capacity(25);
    for _ in 0..25 {
        let started = Instant::now();
        let hits = store.search_logs_fts(&exp.exp_id, "train_loss", None, None, 5)?;
        fast_latencies_us.push(started.elapsed().as_micros());
        assert_eq!(hits.len(), 5);
    }
    fast_latencies_us.sort_unstable();
    let fast_p99_us = fast_latencies_us
        .get(24)
        .copied()
        .ok_or("missing fast latency sample")?;
    assert!(
        fast_p99_us < 50_000,
        "expected 200-chunk FTS5 fast-path p99 < 50ms, got {fast_p99_us}us"
    );

    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn hybrid_search_matches_chinese_and_mixed_ascii_unicode_substrings() -> Result<(), Box<dyn Error>>
{
    use std::collections::HashSet;

    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_unicode")?;
    store.ensure_workspace(&ws)?;
    let exp =
        store.create_experiment(&sample_experiment("ws_unicode", "exp_unicode", None, 1000)?)?;

    let chunks = [
        (1u64, LogStream::Stdout, "第1轮训练进度达到25%，loss=0.82"),
        (
            2u64,
            LogStream::Stderr,
            "[rank0] ProcessGroupNCCL 同步进度超时，等待rank3响应",
        ),
        (
            3u64,
            LogStream::Stdout,
            "[rank1] ProcessGroupNCCL 初始化完成，无错误",
        ),
        (4u64, LogStream::Stdout, "[rank2] NCCL 进度 正常推进至75%"),
        (
            5u64,
            LogStream::Stderr,
            "checkpoint validation übung finished without anomaly",
        ),
        (
            6u64,
            LogStream::Stderr,
            "[rank3] ProcessGroupNCCL 通信进度停滞超过600s",
        ),
    ];

    for (seq, stream, text) in chunks {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: seq == 2 || seq == 6,
            content_text: text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    let pure_cn = store.search_logs_fts(&exp.exp_id, "进度", None, None, 10)?;
    assert_eq!(
        pure_cn.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![1, 2, 4, 6]
    );
    let pure_cn_ids: HashSet<i64> = pure_cn.iter().map(|c| c.chunk_id).collect();
    assert_eq!(pure_cn_ids.len(), pure_cn.len());

    let mixed_ascii_cn = store.search_logs_fts(&exp.exp_id, "NCCL 进度", None, None, 10)?;
    assert_eq!(
        mixed_ascii_cn.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![2, 4, 6]
    );
    let mixed_ids: HashSet<i64> = mixed_ascii_cn.iter().map(|c| c.chunk_id).collect();
    assert_eq!(mixed_ids.len(), mixed_ascii_cn.len());

    let mixed_page1 = store.search_logs_fts(&exp.exp_id, "NCCL 进度", None, None, 2)?;
    assert_eq!(
        mixed_page1.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![2, 4]
    );

    let mixed_page2 = store.search_logs_fts(&exp.exp_id, "NCCL 进度", None, Some(4), 2)?;
    assert_eq!(
        mixed_page2.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![6]
    );

    let mixed_stderr =
        store.search_logs_fts(&exp.exp_id, "NCCL 进度", Some(LogStream::Stderr), None, 10)?;
    assert_eq!(
        mixed_stderr.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![2, 6]
    );

    let unicode_case = store.search_logs_fts(&exp.exp_id, "Übung", None, None, 10)?;
    assert_eq!(
        unicode_case.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![5]
    );
    Ok(())
}

#[test]
fn hybrid_search_parameterizes_sql_special_chars_and_wildcards_literally()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_param_safe")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_param_safe",
        "exp_param_safe",
        None,
        1000,
    )?)?;

    let chunks = [
        (1u64, "MetricMaxRate100%Peak reached on device 0"),
        (2u64, "MetricMaxRate1000Peak reached on device 1"),
        (3u64, "KernelPrefixItem_3Suffix compiled cleanly"),
        (4u64, "KernelPrefixItemX3Suffix compiled cleanly"),
        (5u64, "ParserFatalErr*9Code raised in loader"),
        (6u64, "ParserFatalErrX9Code raised in loader"),
        (7u64, "AuthorO'ReillyBook benchmark finished"),
        (8u64, "torch.cuda.OutOfMemoryError during eval"),
    ];

    for (seq, text) in chunks {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    let pct_hits = store.search_logs_fts(&exp.exp_id, "Rate100%", None, None, 10)?;
    assert_eq!(pct_hits.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![1]);

    let underscore_hits = store.search_logs_fts(&exp.exp_id, "Item_3", None, None, 10)?;
    assert_eq!(
        underscore_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![3]
    );

    let wildcard_hits = store.search_logs_fts(&exp.exp_id, "Err*9", None, None, 10)?;
    assert_eq!(
        wildcard_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![5]
    );

    let quote_hits = store.search_logs_fts(&exp.exp_id, "O'Reilly", None, None, 10)?;
    assert_eq!(
        quote_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![7]
    );

    let nul_hits = store.search_logs_fts(&exp.exp_id, "OutOf\0Memory", None, None, 10)?;
    assert_eq!(nul_hits.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![8]);

    let injection_queries = [
        "' OR 1=1 --",
        "'; DROP TABLE log_chunks; --",
        "foo' UNION SELECT * FROM experiments --",
        "\"%'_;*\\\"",
    ];
    for query in injection_queries {
        let hits = store.search_logs_fts(&exp.exp_id, query, None, None, 10)?;
        assert!(hits.is_empty());
    }

    let intact = store.list_log_chunks(&exp.exp_id, None, None, 20, false)?;
    assert_eq!(intact.len(), 8);
    Ok(())
}

#[test]
fn query_metrics_returns_latest_window_in_ascending_order_for_500_step_run()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_metrics_window")?;
    store.ensure_workspace(&ws)?;

    let single_exp = store.create_experiment(&sample_experiment(
        "ws_metrics_window",
        "exp_single_500",
        None,
        1000,
    )?)?;
    let mut single_batch = Vec::with_capacity(500);
    for step in 1..=500i64 {
        let loss = 2.0 - (step as f64) * 0.003;
        single_batch.push(ExtractedMetric::from_f64(
            "loss",
            Some(step),
            Some((step - 1) / 100 + 1),
            loss,
            None,
            false,
        ));
    }
    store.record_metrics(&single_exp.exp_id, 1, 2000, &single_batch)?;

    let latest_50 = store.query_metrics(&MetricQuery {
        exp_id: single_exp.exp_id.clone(),
        names: None,
        limit: 50,
    })?;
    assert_eq!(latest_50.len(), 50);
    let latest_50_steps: Vec<Option<i64>> = latest_50.iter().map(|m| m.step).collect();
    let expected_451_500: Vec<Option<i64>> = (451..=500).map(Some).collect();
    assert_eq!(latest_50_steps, expected_451_500);
    assert!(
        latest_50
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );

    let latest_10_loss = store.query_metrics(&MetricQuery {
        exp_id: single_exp.exp_id.clone(),
        names: Some(vec!["loss".to_owned()]),
        limit: 10,
    })?;
    assert_eq!(latest_10_loss.len(), 10);
    let latest_10_steps: Vec<Option<i64>> = latest_10_loss.iter().map(|m| m.step).collect();
    let expected_491_500: Vec<Option<i64>> = (491..=500).map(Some).collect();
    assert_eq!(latest_10_steps, expected_491_500);
    assert!(
        latest_10_loss
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );

    let multi_exp = store.create_experiment(&sample_experiment(
        "ws_metrics_window",
        "exp_multi_500",
        None,
        1100,
    )?)?;
    let mut multi_batch = Vec::with_capacity(1000);
    for step in 1..=500i64 {
        let epoch = Some((step - 1) / 100 + 1);
        multi_batch.push(ExtractedMetric::from_f64(
            "train/loss",
            Some(step),
            epoch,
            1.5 - (step as f64) * 0.002,
            None,
            false,
        ));
        multi_batch.push(ExtractedMetric::from_f64(
            "val/acc@1",
            Some(step),
            epoch,
            50.0 + (step as f64) * 0.08,
            Some("%".to_owned()),
            false,
        ));
    }
    store.record_metrics(&multi_exp.exp_id, 2, 3000, &multi_batch)?;

    let latest_20_train_loss = store.query_metrics(&MetricQuery {
        exp_id: multi_exp.exp_id.clone(),
        names: Some(vec!["train/loss".to_owned()]),
        limit: 20,
    })?;
    assert_eq!(latest_20_train_loss.len(), 20);
    assert!(latest_20_train_loss.iter().all(|m| m.name == "train/loss"));
    let expected_481_500: Vec<Option<i64>> = (481..=500).map(Some).collect();
    assert_eq!(
        latest_20_train_loss
            .iter()
            .map(|m| m.step)
            .collect::<Vec<_>>(),
        expected_481_500
    );
    assert!(
        latest_20_train_loss
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );
    let final_loss = latest_20_train_loss
        .last()
        .ok_or("expected final train/loss metric")?;
    assert_eq!(final_loss.step, Some(500));
    assert_eq!(final_loss.value_f64, Some(0.5));

    let latest_10_unfiltered = store.query_metrics(&MetricQuery {
        exp_id: multi_exp.exp_id.clone(),
        names: None,
        limit: 10,
    })?;
    assert_eq!(latest_10_unfiltered.len(), 10);
    let expected_pairs: Vec<(&str, Option<i64>)> = (496..=500)
        .flat_map(|step| [("train/loss", Some(step)), ("val/acc@1", Some(step))])
        .collect();
    let actual_pairs: Vec<(&str, Option<i64>)> = latest_10_unfiltered
        .iter()
        .map(|m| (m.name.as_str(), m.step))
        .collect();
    assert_eq!(actual_pairs, expected_pairs);
    assert!(
        latest_10_unfiltered
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );

    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn query_metrics_preserves_short_run_late_anomalies_and_edge_cases() -> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_metrics_edges")?;
    store.ensure_workspace(&ws)?;

    let short_exp = store.create_experiment(&sample_experiment(
        "ws_metrics_edges",
        "exp_short_run",
        None,
        1000,
    )?)?;
    let short_metrics = vec![
        ExtractedMetric::from_f64("loss", Some(1), Some(1), 0.9, None, false),
        ExtractedMetric::from_f64("acc", Some(1), Some(1), 61.5, Some("%".to_owned()), false),
        ExtractedMetric::from_f64("loss", Some(2), Some(1), 0.7, None, false),
        ExtractedMetric::from_f64("acc", Some(2), Some(1), 72.0, Some("%".to_owned()), false),
        ExtractedMetric::from_f64("loss", Some(3), Some(2), 0.5, None, false),
    ];
    store.record_metrics(&short_exp.exp_id, 1, 1500, &short_metrics)?;

    let all_with_headroom = store.query_metrics(&MetricQuery {
        exp_id: short_exp.exp_id.clone(),
        names: None,
        limit: 20,
    })?;
    let all_exact_limit = store.query_metrics(&MetricQuery {
        exp_id: short_exp.exp_id.clone(),
        names: None,
        limit: 5,
    })?;
    assert_eq!(all_with_headroom, all_exact_limit);
    assert_eq!(all_with_headroom.len(), 5);
    assert_eq!(
        all_with_headroom
            .iter()
            .map(|m| (m.name.as_str(), m.step, m.value_f64))
            .collect::<Vec<_>>(),
        vec![
            ("loss", Some(1), Some(0.9)),
            ("acc", Some(1), Some(61.5)),
            ("loss", Some(2), Some(0.7)),
            ("acc", Some(2), Some(72.0)),
            ("loss", Some(3), Some(0.5)),
        ]
    );
    assert!(
        all_with_headroom
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );

    let anomaly_exp = store.create_experiment(&sample_experiment(
        "ws_metrics_edges",
        "exp_late_anomaly",
        None,
        1200,
    )?)?;
    let mut long_metrics = Vec::with_capacity(501);
    for step in 1..=499i64 {
        long_metrics.push(ExtractedMetric::from_f64(
            "loss",
            Some(step),
            Some(1),
            1.0 / (step as f64),
            None,
            false,
        ));
    }
    long_metrics.push(ExtractedMetric::from_f64(
        "loss",
        Some(500),
        Some(5),
        f64::NAN,
        None,
        false,
    ));
    long_metrics.push(ExtractedMetric::from_f64(
        "grad_norm",
        Some(500),
        Some(5),
        f64::INFINITY,
        None,
        false,
    ));
    store.record_metrics(&anomaly_exp.exp_id, 9, 2500, &long_metrics)?;

    let latest_loss = store.query_metrics(&MetricQuery {
        exp_id: anomaly_exp.exp_id.clone(),
        names: Some(vec!["loss".to_owned()]),
        limit: 20,
    })?;
    assert_eq!(latest_loss.len(), 20);
    assert_eq!(latest_loss[0].step, Some(481));
    assert!(!latest_loss[0].is_anomaly);
    let final_nan = latest_loss.last().ok_or("expected final NaN loss metric")?;
    assert_eq!(final_nan.step, Some(500));
    assert_eq!(final_nan.value_f64, None);
    assert_eq!(final_nan.special_value, Some(MetricSpecialValue::Nan));
    assert!(final_nan.is_anomaly);

    let latest_any = store.query_metrics(&MetricQuery {
        exp_id: anomaly_exp.exp_id.clone(),
        names: None,
        limit: 2,
    })?;
    assert_eq!(latest_any.len(), 2);
    assert_eq!(latest_any[0].name, "loss");
    assert_eq!(latest_any[0].special_value, Some(MetricSpecialValue::Nan));
    assert!(latest_any[0].is_anomaly);
    assert_eq!(latest_any[1].name, "grad_norm");
    assert_eq!(
        latest_any[1].special_value,
        Some(MetricSpecialValue::PosInf)
    );
    assert!(latest_any[1].is_anomaly);

    let latest_one = store.query_metrics(&MetricQuery {
        exp_id: anomaly_exp.exp_id.clone(),
        names: None,
        limit: 1,
    })?;
    assert_eq!(latest_one.len(), 1);
    assert_eq!(latest_one[0].name, "grad_norm");
    assert_eq!(latest_one[0].step, Some(500));

    assert!(
        store
            .query_metrics(&MetricQuery {
                exp_id: anomaly_exp.exp_id.clone(),
                names: None,
                limit: 0,
            })?
            .is_empty()
    );
    assert!(
        store
            .query_metrics(&MetricQuery {
                exp_id: anomaly_exp.exp_id.clone(),
                names: Some(vec!["loss".to_owned()]),
                limit: 0,
            })?
            .is_empty()
    );
    assert!(
        store
            .query_metrics(&MetricQuery {
                exp_id: anomaly_exp.exp_id.clone(),
                names: Some(Vec::new()),
                limit: 20,
            })?
            .is_empty()
    );
    assert!(
        store
            .query_metrics(&MetricQuery {
                exp_id: anomaly_exp.exp_id,
                names: Some(vec!["nonexistent_metric".to_owned()]),
                limit: 20,
            })?
            .is_empty()
    );
    Ok(())
}

#[test]
fn saturated_unfiltered_query_metrics_retains_rare_series_and_early_anomalies()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_metric_retention")?;
    store.ensure_workspace(&ws)?;

    let exp = store.create_experiment(&sample_experiment(
        "ws_metric_retention",
        "exp_5002_rows",
        None,
        1000,
    )?)?;

    let mut batch = Vec::with_capacity(5002);
    batch.push(ExtractedMetric::from_f64(
        "val/acc@1",
        Some(100),
        Some(1),
        88.75,
        Some("%".to_owned()),
        false,
    ));
    batch.push(ExtractedMetric::from_f64(
        "grad_norm",
        Some(105),
        Some(1),
        f64::INFINITY,
        None,
        false,
    ));
    for step in 101..=2600i64 {
        let epoch = Some((step - 1) / 500 + 1);
        batch.push(ExtractedMetric::from_f64(
            "train/loss",
            Some(step),
            epoch,
            2.0 - (step as f64) * 0.0005,
            None,
            false,
        ));
        batch.push(ExtractedMetric::from_f64(
            "grad_norm",
            Some(step),
            epoch,
            0.5 + ((step % 10) as f64) * 0.01,
            None,
            false,
        ));
    }
    assert_eq!(batch.len(), 5002);
    store.record_metrics(&exp.exp_id, 1, 2000, &batch)?;

    let retained_20 = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id.clone(),
        names: None,
        limit: 20,
    })?;
    assert_eq!(retained_20.len(), 20);
    assert!(
        retained_20
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );
    let val_20 = retained_20
        .iter()
        .find(|m| m.name == "val/acc@1")
        .ok_or("expected val/acc@1 to be retained in limit=20")?;
    assert_eq!(val_20.step, Some(100));
    assert_eq!(val_20.value_f64, Some(88.75));
    assert_eq!(val_20.unit.as_deref(), Some("%"));
    assert!(!val_20.is_anomaly);

    let anom_20 = retained_20
        .iter()
        .find(|m| m.name == "grad_norm" && m.is_anomaly)
        .ok_or("expected early anomalous grad_norm to be retained in limit=20")?;
    assert_eq!(anom_20.step, Some(105));
    assert_eq!(anom_20.value_f64, None);
    assert_eq!(anom_20.special_value, Some(MetricSpecialValue::PosInf));
    assert!(anom_20.is_anomaly);

    assert!(
        retained_20
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(2600))
    );
    assert!(
        retained_20
            .iter()
            .any(|m| m.name == "grad_norm" && m.step == Some(2600) && !m.is_anomaly)
    );

    let retained_4096 = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id.clone(),
        names: None,
        limit: 4096,
    })?;
    assert_eq!(retained_4096.len(), 4096);
    assert!(
        retained_4096
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );
    assert!(
        retained_4096
            .iter()
            .any(|m| m.name == "val/acc@1" && m.step == Some(100) && m.value_f64 == Some(88.75))
    );
    assert!(
        retained_4096
            .iter()
            .any(|m| m.name == "grad_norm" && m.step == Some(105) && m.is_anomaly)
    );
    assert!(
        retained_4096
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(2600))
    );
    assert!(
        retained_4096
            .iter()
            .any(|m| m.name == "grad_norm" && m.step == Some(2600) && !m.is_anomaly)
    );

    let filtered_20 = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id,
        names: Some(vec!["train/loss".to_owned()]),
        limit: 20,
    })?;
    assert_eq!(filtered_20.len(), 20);
    assert!(filtered_20.iter().all(|m| m.name == "train/loss"));
    let expected_steps: Vec<Option<i64>> = (2581..=2600).map(Some).collect();
    assert_eq!(
        filtered_20.iter().map(|m| m.step).collect::<Vec<_>>(),
        expected_steps
    );
    assert!(
        filtered_20
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );

    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn query_metrics_retention_caps_many_distinct_series_and_preserves_unsaturated_runs()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_metric_retention_edges")?;
    store.ensure_workspace(&ws)?;

    let many_exp = store.create_experiment(&sample_experiment(
        "ws_metric_retention_edges",
        "exp_30_series",
        None,
        1000,
    )?)?;
    let mut series_batch = Vec::with_capacity(80);
    for idx in 1..=30i64 {
        series_batch.push(ExtractedMetric::from_f64(
            format!("metric_{idx:02}"),
            Some(1),
            Some(1),
            idx as f64,
            None,
            false,
        ));
    }
    for step in 2..=51i64 {
        series_batch.push(ExtractedMetric::from_f64(
            "metric_30",
            Some(step),
            Some(2),
            30.0 + step as f64,
            None,
            false,
        ));
    }
    store.record_metrics(&many_exp.exp_id, 1, 2000, &series_batch)?;

    let capped = store.query_metrics(&MetricQuery {
        exp_id: many_exp.exp_id,
        names: None,
        limit: 10,
    })?;
    assert_eq!(capped.len(), 10);
    assert!(
        capped
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );
    let expected_names: Vec<String> = (21..=30).map(|idx| format!("metric_{idx:02}")).collect();
    let actual_names: Vec<String> = capped.iter().map(|m| m.name.clone()).collect();
    assert_eq!(actual_names, expected_names);
    let latest_m30 = capped.last().ok_or("expected metric_30 as newest row")?;
    assert_eq!(latest_m30.name, "metric_30");
    assert_eq!(latest_m30.step, Some(51));
    assert_eq!(latest_m30.value_f64, Some(81.0));

    let unsat_exp = store.create_experiment(&sample_experiment(
        "ws_metric_retention_edges",
        "exp_unsat_5",
        None,
        1100,
    )?)?;
    let unsat_batch = vec![
        ExtractedMetric::from_f64("train/loss", Some(1), Some(1), 1.2, None, false),
        ExtractedMetric::from_f64(
            "val/acc@1",
            Some(1),
            Some(1),
            71.0,
            Some("%".to_owned()),
            false,
        ),
        ExtractedMetric::from_f64("train/loss", Some(2), Some(1), 0.9, None, false),
        ExtractedMetric::from_f64("grad_norm", Some(2), Some(1), f64::NAN, None, false),
        ExtractedMetric::from_f64("train/loss", Some(3), Some(2), 0.7, None, false),
    ];
    store.record_metrics(&unsat_exp.exp_id, 1, 2100, &unsat_batch)?;

    let unsat = store.query_metrics(&MetricQuery {
        exp_id: unsat_exp.exp_id,
        names: None,
        limit: 20,
    })?;
    assert_eq!(unsat.len(), 5);
    assert!(
        unsat
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );
    assert_eq!(
        unsat
            .iter()
            .map(|m| (m.name.as_str(), m.step))
            .collect::<Vec<_>>(),
        vec![
            ("train/loss", Some(1)),
            ("val/acc@1", Some(1)),
            ("train/loss", Some(2)),
            ("grad_norm", Some(2)),
            ("train/loss", Some(3)),
        ]
    );
    Ok(())
}

#[test]
fn query_metrics_matches_paper_cased_queries_against_lowercased_rows_in_ascending_order()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_case_tolerant")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_case_tolerant",
        "exp_paper_case",
        None,
        1000,
    )?)?;

    let stored = vec![
        ExtractedMetric::from_f64(
            "acc@1",
            Some(10),
            Some(1),
            81.25,
            Some("%".to_owned()),
            false,
        ),
        ExtractedMetric::from_f64("train/loss", Some(10), Some(1), 0.72, None, false),
        ExtractedMetric::from_f64("coco/bbox_map", Some(20), Some(2), 45.8, None, false),
        ExtractedMetric::from_f64("val_loss", Some(30), Some(3), 0.31, None, false),
    ];
    store.record_metrics(&exp.exp_id, 1, 2000, &stored)?;

    let matched = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id,
        names: Some(vec![
            "Acc@1".to_owned(),
            "coco/bbox_mAP".to_owned(),
            "Val_Loss".to_owned(),
        ]),
        limit: 20,
    })?;
    assert_eq!(matched.len(), 3);
    assert!(
        matched
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );
    assert_eq!(
        matched
            .iter()
            .map(|m| (m.name.as_str(), m.step, m.value_f64))
            .collect::<Vec<_>>(),
        vec![
            ("acc@1", Some(10), Some(81.25)),
            ("coco/bbox_map", Some(20), Some(45.8)),
            ("val_loss", Some(30), Some(0.31)),
        ]
    );
    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn query_metrics_preserves_custom_exact_case_without_duplicate_rows() -> Result<(), Box<dyn Error>>
{
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_exact_case")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_exact_case",
        "exp_custom_case",
        None,
        1000,
    )?)?;

    let stored = vec![
        ExtractedMetric::from_f64("CustomScore", Some(5), Some(1), 99.5, None, false),
        ExtractedMetric::from_f64("train/loss", Some(5), Some(1), 0.42, None, false),
    ];
    store.record_metrics(&exp.exp_id, 2, 2100, &stored)?;

    let exact_hit = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id.clone(),
        names: Some(vec!["CustomScore".to_owned()]),
        limit: 10,
    })?;
    assert_eq!(exact_hit.len(), 1);
    assert_eq!(exact_hit[0].name, "CustomScore");
    assert_eq!(exact_hit[0].value_f64, Some(99.5));

    let dedup_hit = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id,
        names: Some(vec![
            "CustomScore".to_owned(),
            "customscore".to_owned(),
            "CustomScore".to_owned(),
        ]),
        limit: 10,
    })?;
    assert_eq!(dedup_hit.len(), 1);
    assert_eq!(dedup_hit[0].metric_id, exact_hit[0].metric_id);
    assert_eq!(dedup_hit[0].name, "CustomScore");
    assert_eq!(dedup_hit[0].value_f64, Some(99.5));
    Ok(())
}

#[test]
fn expanded_case_tolerant_metric_query_uses_index_and_avoids_full_scan()
-> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("expanded_metrics_plan")?;
    let store = SqliteExperimentStore::open(&temp.db_path)?;
    let ws = sample_workspace("ws_plan_case")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_plan_case",
        "exp_plan_case",
        None,
        1000,
    )?)?;

    store.record_metrics(
        &exp.exp_id,
        1,
        2200,
        &[
            ExtractedMetric::from_f64("acc@1", Some(1), Some(1), 70.0, None, false),
            ExtractedMetric::from_f64("coco/bbox_map", Some(1), Some(1), 41.2, None, false),
            ExtractedMetric::from_f64("val_loss", Some(1), Some(1), 0.65, None, false),
        ],
    )?;
    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    drop(store);

    let raw_conn = Connection::open(&temp.db_path)?;
    let mut stmt = raw_conn.prepare(
        "EXPLAIN QUERY PLAN \
         SELECT metric_id, exp_id, name, step, epoch, value_f64, special_value, \
                unit, is_anomaly, source_seq, recorded_at_ms \
         FROM metrics \
         WHERE exp_id = ?1 AND name IN (?2, ?3, ?4, ?5, ?6, ?7) \
         ORDER BY metric_id DESC \
         LIMIT ?8;",
    )?;
    let mut rows = stmt.query(rusqlite::params![
        "exp_plan_case",
        "Acc@1",
        "acc@1",
        "coco/bbox_mAP",
        "coco/bbox_map",
        "Val_Loss",
        "val_loss",
        20i64,
    ])?;
    let mut details = Vec::new();
    while let Some(row) = rows.next()? {
        let detail: String = row.get(3)?;
        details.push(detail);
    }
    let combined = details.join(" | ");
    assert!(
        combined.contains("idx_metrics_exp_name_step"),
        "expected expanded metric filter to use idx_metrics_exp_name_step, got: {combined}"
    );
    assert!(
        !combined.contains("SCAN metrics"),
        "expected expanded metric filter to avoid full table scan, got: {combined}"
    );
    Ok(())
}

#[test]
fn filtered_query_metrics_retains_rare_series_and_early_anomaly_across_5000_steps()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_filtered_retention_5000")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_filtered_retention_5000",
        "exp_filtered_5000",
        None,
        1000,
    )?)?;

    let mut batch = Vec::with_capacity(5003);
    for step in 1..=5000i64 {
        let epoch = Some((step - 1) / 1000 + 1);
        let value = if step == 50 {
            f64::NAN
        } else {
            2.0 - (step as f64) * 0.0003
        };
        batch.push(ExtractedMetric::from_f64(
            "train/loss",
            Some(step),
            epoch,
            value,
            None,
            false,
        ));
        if step == 100 {
            batch.push(ExtractedMetric::from_f64(
                "val/acc@1",
                Some(100),
                epoch,
                70.5,
                Some("%".to_owned()),
                false,
            ));
        }
        if step == 500 {
            batch.push(ExtractedMetric::from_f64(
                "val/acc@1",
                Some(500),
                epoch,
                91.25,
                Some("%".to_owned()),
                false,
            ));
        }
    }
    store.record_metrics(&exp.exp_id, 1, 2000, &batch)?;

    let filtered_20 = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id.clone(),
        names: Some(vec!["train/loss".to_owned(), "val/acc@1".to_owned()]),
        limit: 20,
    })?;
    assert_eq!(filtered_20.len(), 20);
    assert!(
        filtered_20
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );
    assert!(
        filtered_20
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(50) && m.is_anomaly)
    );
    assert!(
        filtered_20
            .iter()
            .any(|m| m.name == "val/acc@1" && m.step == Some(500) && m.value_f64 == Some(91.25))
    );
    assert!(
        filtered_20
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(5000))
    );

    let filtered_mixed_case = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id.clone(),
        names: Some(vec!["Train/Loss".to_owned(), "Val/Acc@1".to_owned()]),
        limit: 20,
    })?;
    assert_eq!(filtered_mixed_case, filtered_20);

    let wide_4096 = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id.clone(),
        names: None,
        limit: 4096,
    })?;
    assert_eq!(wide_4096.len(), 4096);
    assert!(
        wide_4096
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );
    assert!(
        wide_4096
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(1))
    );
    assert!(
        wide_4096
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(50) && m.is_anomaly)
    );
    assert!(
        wide_4096
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(5000))
    );
    assert!(
        wide_4096
            .iter()
            .any(|m| m.name == "val/acc@1" && m.step == Some(100) && m.value_f64 == Some(70.5))
    );
    assert!(
        wide_4096
            .iter()
            .any(|m| m.name == "val/acc@1" && m.step == Some(500) && m.value_f64 == Some(91.25))
    );

    let wide_filtered_4096 = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id,
        names: Some(vec!["Train/Loss".to_owned(), "Val/Acc@1".to_owned()]),
        limit: 4096,
    })?;
    assert_eq!(wide_filtered_4096, wide_4096);
    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn early_camelcase_and_interleaved_hybrid_search_pagination_has_zero_skips_or_duplicates()
-> Result<(), Box<dyn Error>> {
    use std::collections::HashSet;

    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_c16_camelcase")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_c16_camelcase",
        "exp_c16_interleaved",
        None,
        1000,
    )?)?;

    let mut expected_seqs = Vec::new();
    for seq in 1..=20u64 {
        let (stream, text, has_fatal_trace, should_match) = match seq {
            1 => (
                LogStream::Stderr,
                "EARLY_CAMELCASE_HIT torch.cuda.OutOfMemoryError: alloc 24 GiB".to_owned(),
                true,
                true,
            ),
            4 | 7 | 13 => (
                LogStream::Stderr,
                format!("seq={seq} torch.cuda.OutOfMemoryError during backward"),
                true,
                true,
            ),
            2 | 3 | 5 | 8 | 9 | 10 | 11 | 12 | 15 | 18 | 19 => (
                LogStream::Stdout,
                format!("seq={seq} standalone OutOfMemory warning"),
                false,
                true,
            ),
            _ => (
                LogStream::Stdout,
                format!("seq={seq} steady training step loss=0.25"),
                false,
                false,
            ),
        };
        if should_match {
            expected_seqs.push(seq);
        }
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace,
            content_text: text,
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    let mut collected_seqs = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut cursor = None;
    loop {
        let page = store.search_logs_fts(&exp.exp_id, "OutOfMemory", None, cursor, 5)?;
        if page.is_empty() {
            break;
        }
        assert!(page.len() <= 5);
        for chunk in &page {
            assert!(seen_ids.insert(chunk.chunk_id));
            collected_seqs.push(chunk.seq);
        }
        cursor = page.last().map(|c| c.seq);
    }
    assert_eq!(collected_seqs, expected_seqs);

    let first_page = store.search_logs_fts(&exp.exp_id, "OutOfMemory", None, None, 5)?;
    assert_eq!(
        first_page.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5]
    );
    assert!(first_page[0].content_text.contains("EARLY_CAMELCASE_HIT"));

    let stderr_only =
        store.search_logs_fts(&exp.exp_id, "OutOfMemory", Some(LogStream::Stderr), None, 2)?;
    assert_eq!(
        stderr_only.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![1, 4]
    );
    let stderr_page2 = store.search_logs_fts(
        &exp.exp_id,
        "OutOfMemory",
        Some(LogStream::Stderr),
        Some(4),
        2,
    )?;
    assert_eq!(
        stderr_page2.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![7, 13]
    );

    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn dual_stream_shared_seq_camelcase_hit_is_never_skipped_when_fts_fills_limit()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_dual_stream_seq")?;
    store.ensure_workspace(&ws)?;

    let exp_stderr_first = store.create_experiment(&sample_experiment(
        "ws_dual_stream_seq",
        "exp_dual_stderr_first",
        None,
        1000,
    )?)?;
    let camel_text = "EARLY_DUAL_STREAM torch.cuda.OutOfMemoryError";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_stderr_first.exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: camel_text.len(),
        compacted_bytes: camel_text.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: camel_text.to_owned(),
        artifact_ref: None,
        created_at_ms: 1001,
    })?;
    for seq in 1..=5u64 {
        let text = format!("stdout seq={seq} standalone OutOfMemory");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_stderr_first.exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: None,
            created_at_ms: 1001 + seq as i64,
        })?;
    }

    let hits_first =
        store.search_logs_fts(&exp_stderr_first.exp_id, "OutOfMemory", None, None, 5)?;
    assert_eq!(hits_first.len(), 5);
    assert_eq!(
        hits_first
            .iter()
            .map(|c| (c.stream, c.seq))
            .collect::<Vec<_>>(),
        vec![
            (LogStream::Stderr, 1),
            (LogStream::Stdout, 1),
            (LogStream::Stdout, 2),
            (LogStream::Stdout, 3),
            (LogStream::Stdout, 4),
        ]
    );
    assert!(hits_first[0].content_text.contains("EARLY_DUAL_STREAM"));

    let exp_stdout_first = store.create_experiment(&sample_experiment(
        "ws_dual_stream_seq",
        "exp_dual_stdout_first",
        None,
        2000,
    )?)?;
    for seq in 1..=5u64 {
        let text = format!("stdout seq={seq} standalone OutOfMemory");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_stdout_first.exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: None,
            created_at_ms: 2000 + seq as i64,
        })?;
    }
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_stdout_first.exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: camel_text.len(),
        compacted_bytes: camel_text.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: camel_text.to_owned(),
        artifact_ref: None,
        created_at_ms: 2010,
    })?;

    let hits_second =
        store.search_logs_fts(&exp_stdout_first.exp_id, "OutOfMemory", None, None, 5)?;
    assert_eq!(hits_second.len(), 5);
    assert_eq!(
        hits_second
            .iter()
            .map(|c| (c.stream, c.seq))
            .collect::<Vec<_>>(),
        vec![
            (LogStream::Stdout, 1),
            (LogStream::Stderr, 1),
            (LogStream::Stdout, 2),
            (LogStream::Stdout, 3),
            (LogStream::Stdout, 4),
        ]
    );
    assert!(hits_second[1].content_text.contains("EARLY_DUAL_STREAM"));

    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn zero_seq_camelcase_hit_is_never_skipped_when_fts_fills_limit() -> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_zero_seq")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_zero_seq",
        "exp_zero_seq",
        None,
        1000,
    )?)?;

    let zero_text = "EARLY_ZERO_SEQ torch.cuda.OutOfMemoryError";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp.exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 0,
        raw_bytes: zero_text.len(),
        compacted_bytes: zero_text.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: zero_text.to_owned(),
        artifact_ref: None,
        created_at_ms: 1000,
    })?;
    for seq in 1..=5u64 {
        let text = format!("stdout seq={seq} standalone OutOfMemory");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    let page1 = store.search_logs_fts(&exp.exp_id, "OutOfMemory", None, None, 5)?;
    assert_eq!(
        page1.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4]
    );
    assert_eq!(page1[0].stream, LogStream::Stderr);
    assert!(page1[0].content_text.contains("EARLY_ZERO_SEQ"));

    let page2 = store.search_logs_fts(&exp.exp_id, "OutOfMemory", None, Some(4), 5)?;
    assert_eq!(page2.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![5]);

    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn query_metrics_trims_padded_names_skips_blank_entries_and_retains_rare_series()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_c18_trimmed_names")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_c18_trimmed_names",
        "exp_c18_trimmed",
        None,
        1000,
    )?)?;

    store.record_metrics(
        &exp.exp_id,
        1,
        2000,
        &[
            ExtractedMetric::from_f64("train/loss", Some(10), Some(1), 0.61, None, false),
            ExtractedMetric::from_f64(
                "val/acc@1",
                Some(10),
                Some(1),
                83.5,
                Some("%".to_owned()),
                false,
            ),
            ExtractedMetric::from_f64("grad_norm", Some(10), Some(1), 1.4, None, false),
        ],
    )?;

    let padded = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id.clone(),
        names: Some(vec!["  Train/Loss ".to_owned(), " Val/Acc@1 ".to_owned()]),
        limit: 20,
    })?;
    assert_eq!(
        padded
            .iter()
            .map(|m| (m.name.as_str(), m.value_f64))
            .collect::<Vec<_>>(),
        vec![("train/loss", Some(0.61)), ("val/acc@1", Some(83.5))]
    );

    let all_blank = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id.clone(),
        names: Some(vec!["   ".to_owned(), "\t".to_owned(), "".to_owned()]),
        limit: 20,
    })?;
    assert!(all_blank.is_empty());

    let mixed_blank = store.query_metrics(&MetricQuery {
        exp_id: exp.exp_id,
        names: Some(vec![
            "  ".to_owned(),
            " Train/Loss ".to_owned(),
            "".to_owned(),
        ]),
        limit: 20,
    })?;
    assert_eq!(mixed_blank.len(), 1);
    assert_eq!(mixed_blank[0].name, "train/loss");
    assert_eq!(mixed_blank[0].value_f64, Some(0.61));

    let sat_exp = store.create_experiment(&sample_experiment(
        "ws_c18_trimmed_names",
        "exp_c18_saturated_5000",
        None,
        3000,
    )?)?;
    let mut batch = Vec::with_capacity(5002);
    for step in 1..=5000i64 {
        let epoch = Some((step - 1) / 1000 + 1);
        batch.push(ExtractedMetric::from_f64(
            "train/loss",
            Some(step),
            epoch,
            2.2 - (step as f64) * 0.0003,
            None,
            false,
        ));
        if step == 100 {
            batch.push(ExtractedMetric::from_f64(
                "val/acc@1",
                Some(100),
                epoch,
                72.0,
                Some("%".to_owned()),
                false,
            ));
        }
        if step == 500 {
            batch.push(ExtractedMetric::from_f64(
                "val/acc@1",
                Some(500),
                epoch,
                92.5,
                Some("%".to_owned()),
                false,
            ));
        }
    }
    store.record_metrics(&sat_exp.exp_id, 1, 3100, &batch)?;

    let sat_20 = store.query_metrics(&MetricQuery {
        exp_id: sat_exp.exp_id.clone(),
        names: Some(vec!["  Train/Loss ".to_owned(), " Val/Acc@1 ".to_owned()]),
        limit: 20,
    })?;
    assert_eq!(sat_20.len(), 20);
    assert!(
        sat_20
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );
    assert!(
        sat_20
            .iter()
            .any(|m| m.name == "val/acc@1" && m.step == Some(500) && m.value_f64 == Some(92.5))
    );
    assert!(
        sat_20
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(5000))
    );

    let sat_4096 = store.query_metrics(&MetricQuery {
        exp_id: sat_exp.exp_id,
        names: Some(vec!["  Train/Loss ".to_owned(), " Val/Acc@1 ".to_owned()]),
        limit: 4096,
    })?;
    assert_eq!(sat_4096.len(), 4096);
    assert!(
        sat_4096
            .windows(2)
            .all(|pair| pair[0].metric_id < pair[1].metric_id)
    );
    assert!(
        sat_4096
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(1))
    );
    assert!(
        sat_4096
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(5000))
    );
    assert!(
        sat_4096
            .iter()
            .any(|m| m.name == "val/acc@1" && m.step == Some(100) && m.value_f64 == Some(72.0))
    );
    assert!(
        sat_4096
            .iter()
            .any(|m| m.name == "val/acc@1" && m.step == Some(500) && m.value_f64 == Some(92.5))
    );
    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn search_logs_fts_symbol_exact_cpp_ignores_gcc_minus_c_false_positives()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_c20_cpp_exact")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_c20_cpp_exact",
        "exp_c20_cpp_exact",
        None,
        1000,
    )?)?;

    for seq in 1..=15u64 {
        let idx = seq - 1;
        let text = format!("build step {idx}: gcc -c src/module_{idx}.c -o build/module_{idx}.o");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    let cpp_fatal = "fatal: C++ ABI mismatch (_GLIBCXX_USE_CXX11_ABI=0) REAL_CPP_SENTINEL";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp.exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 16,
        raw_bytes: cpp_fatal.len(),
        compacted_bytes: cpp_fatal.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: cpp_fatal.to_owned(),
        artifact_ref: None,
        created_at_ms: 1016,
    })?;

    let hits = store.search_logs_fts(&exp.exp_id, "C++", None, None, 5)?;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].seq, 16);
    assert_eq!(hits[0].stream, LogStream::Stderr);
    assert!(hits[0].content_text.contains("REAL_CPP_SENTINEL"));
    assert!(hits.iter().all(|c| !c.content_text.contains("gcc -c")));
    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn search_logs_fts_symbol_exact_filters_compiler_error_lr_and_metric_symbols()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_c20_symbols")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_c20_symbols",
        "exp_c20_symbols",
        None,
        1000,
    )?)?;

    let chunks = [
        (
            1u64,
            LogStream::Stdout,
            "gcc -g -O2 src/kernel.c -o build/kernel.o",
        ),
        (
            2u64,
            LogStream::Stderr,
            "g++ -std=c++17 src/ops.cc -o build/ops.o",
        ),
        (
            3u64,
            LogStream::Stdout,
            "error note E0308 reference without brackets",
        ),
        (
            4u64,
            LogStream::Stderr,
            "error[E0308]: mismatched types in tensor op",
        ),
        (
            5u64,
            LogStream::Stdout,
            "config lr schedule 1e 4 warmup finished",
        ),
        (
            6u64,
            LogStream::Stdout,
            "optimizer adamw lr=1e-4 weight_decay=0.01",
        ),
        (7u64, LogStream::Stdout, "eval epoch 1 Acc summary logged"),
        (
            8u64,
            LogStream::Stdout,
            "eval epoch 1 Acc@1=78.42% Acc@5=94.10%",
        ),
        (9u64, LogStream::Stdout, "dataset mnt data imagenet 1k note"),
        (
            10u64,
            LogStream::Stdout,
            "loading /mnt/data/imagenet-1k/val.tar",
        ),
    ];
    for (seq, stream, text) in chunks {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: stream == LogStream::Stderr,
            content_text: text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    let gpp_hits = store.search_logs_fts(&exp.exp_id, "g++", None, None, 5)?;
    assert_eq!(gpp_hits.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![2]);

    let rustc_hits = store.search_logs_fts(&exp.exp_id, "error[E0308]", None, None, 5)?;
    assert_eq!(
        rustc_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![4]
    );

    let lr_hits = store.search_logs_fts(&exp.exp_id, "lr=1e-4", None, None, 5)?;
    assert_eq!(lr_hits.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![6]);

    let acc_hits = store.search_logs_fts(&exp.exp_id, "Acc@1", None, None, 5)?;
    assert_eq!(acc_hits.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![8]);

    let path_hits = store.search_logs_fts(&exp.exp_id, "/mnt/data/imagenet-1k", None, None, 5)?;
    assert_eq!(
        path_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![10]
    );

    let acc_lower_hits = store.search_logs_fts(&exp.exp_id, "acc@1", None, None, 5)?;
    assert_eq!(
        acc_lower_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![8]
    );

    let cpp17_hits = store.search_logs_fts(&exp.exp_id, "C++17", None, None, 5)?;
    assert_eq!(
        cpp17_hits.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![2]
    );

    Ok(())
}

#[test]
fn search_logs_fts_unicode_symbol_term_filters_distractors_with_limit() -> Result<(), Box<dyn Error>>
{
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_c20_unicode_sym")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_c20_unicode_sym",
        "exp_c20_unicode_sym",
        None,
        1000,
    )?)?;

    let chunks = [
        (1u64, "step 1 精度 99 评估完成 (无等号)"),
        (2u64, "step 2 精度 99 指标记录"),
        (3u64, "step 3 精度 99 基线检查"),
        (4u64, "step 4 checkpoint 精度=99% 已保存 FIRST_UNICODE_HIT"),
        (5u64, "step 5 精度 99 噪声日志"),
        (6u64, "step 6 eval 精度=99% 达标 SECOND_UNICODE_HIT"),
        (7u64, "step 7 final 精度=99% 完成 THIRD_UNICODE_HIT"),
        (8u64, "step 8 model übung=10% C++ verified MIXED_CASE_HIT"),
    ];
    for (seq, text) in chunks {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    let top2 = store.search_logs_fts(&exp.exp_id, "精度=99%", None, None, 2)?;
    assert_eq!(top2.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![4, 6]);
    assert!(top2[0].content_text.contains("FIRST_UNICODE_HIT"));
    assert!(top2[1].content_text.contains("SECOND_UNICODE_HIT"));

    let next_page = store.search_logs_fts(&exp.exp_id, "精度=99%", None, Some(6), 2)?;
    assert_eq!(next_page.iter().map(|c| c.seq).collect::<Vec<_>>(), vec![7]);
    assert!(next_page[0].content_text.contains("THIRD_UNICODE_HIT"));

    let mixed_unicode_case = store.search_logs_fts(&exp.exp_id, "c++ Übung=10%", None, None, 5)?;
    assert_eq!(
        mixed_unicode_case.iter().map(|c| c.seq).collect::<Vec<_>>(),
        vec![8]
    );
    assert!(
        mixed_unicode_case[0]
            .content_text
            .contains("MIXED_CASE_HIT")
    );
    Ok(())
}

#[test]
fn search_logs_fts_dual_stream_shared_seq_and_zero_seq_symbol_query_preserves_sr012()
-> Result<(), Box<dyn Error>> {
    use std::collections::HashSet;

    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_c20_sr012_sym")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_c20_sr012_sym",
        "exp_c20_sr012_sym",
        None,
        1000,
    )?)?;

    let rows = [
        (
            0u64,
            LogStream::Stderr,
            "ZERO_SEQ_STDERR libstdc++ ABI mismatch",
            true,
        ),
        (
            0u64,
            LogStream::Stdout,
            "ZERO_SEQ_STDOUT C++ compiler probe ok",
            false,
        ),
        (
            1u64,
            LogStream::Stdout,
            "build step 1: gcc -c src/a.c -o build/a.o",
            false,
        ),
        (
            1u64,
            LogStream::Stderr,
            "SHARED_SEQ_1_STDERR libstdc++ symbol missing",
            true,
        ),
        (
            2u64,
            LogStream::Stdout,
            "SHARED_SEQ_2_STDOUT C++ header detected",
            false,
        ),
        (
            2u64,
            LogStream::Stderr,
            "SHARED_SEQ_2_STDERR C++ linker failure",
            true,
        ),
        (
            3u64,
            LogStream::Stdout,
            "build step 3: gcc -c src/b.c -o build/b.o",
            false,
        ),
        (
            4u64,
            LogStream::Stdout,
            "SEQ_4_STDOUT C++ runtime ready",
            false,
        ),
        (
            5u64,
            LogStream::Stdout,
            "SEQ_5_STDOUT C++ test passed",
            false,
        ),
    ];
    for (idx, (seq, stream, text, has_fatal_trace)) in rows.into_iter().enumerate() {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace,
            content_text: text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1000 + idx as i64,
        })?;
    }

    let page1 = store.search_logs_fts(&exp.exp_id, "C++", None, None, 5)?;
    assert_eq!(page1.len(), 5);
    assert_eq!(
        page1.iter().map(|c| (c.stream, c.seq)).collect::<Vec<_>>(),
        vec![
            (LogStream::Stderr, 0),
            (LogStream::Stdout, 0),
            (LogStream::Stderr, 1),
            (LogStream::Stdout, 2),
            (LogStream::Stderr, 2),
        ]
    );
    assert!(page1[0].content_text.contains("ZERO_SEQ_STDERR"));
    assert!(page1[1].content_text.contains("ZERO_SEQ_STDOUT"));
    assert!(page1[2].content_text.contains("SHARED_SEQ_1_STDERR"));
    assert!(page1.iter().all(|c| !c.content_text.contains("gcc -c")));
    let ids: HashSet<i64> = page1.iter().map(|c| c.chunk_id).collect();
    assert_eq!(ids.len(), page1.len());

    let page2 = store.search_logs_fts(&exp.exp_id, "C++", None, Some(2), 5)?;
    assert_eq!(
        page2.iter().map(|c| (c.stream, c.seq)).collect::<Vec<_>>(),
        vec![(LogStream::Stdout, 4), (LogStream::Stdout, 5)]
    );

    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn search_logs_fts_quoted_phrase_skips_hyphenated_decoys_under_limit() -> Result<(), Box<dyn Error>>
{
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_c26_v24a_phrase")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_c26_v24a_phrase",
        "exp_c26_v24a_phrase",
        None,
        1000,
    )?)?;

    for i in 0..6u64 {
        let text = format!("INFO chunk_{i} out-of-memory guard enabled on device {i}");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream: LogStream::Stdout,
            seq: i + 1,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: None,
            created_at_ms: 1001 + i as i64,
        })?;
    }

    let sentinel = "FATAL real out of memory event REAL_PHRASE_SENTINEL";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp.exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 7,
        raw_bytes: sentinel.len(),
        compacted_bytes: sentinel.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: sentinel.to_owned(),
        artifact_ref: None,
        created_at_ms: 1007,
    })?;

    let hits = store.search_logs_fts(&exp.exp_id, "\"out of memory\"", None, None, 3)?;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].seq, 7);
    assert_eq!(hits[0].stream, LogStream::Stderr);
    assert!(hits[0].content_text.contains("REAL_PHRASE_SENTINEL"));
    assert!(
        hits.iter()
            .all(|c| !c.content_text.contains("out-of-memory"))
    );
    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn search_logs_fts_unicode_quoted_phrase_skips_hyphenated_decoys_under_limit()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_c26_unicode_phrase")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_c26_unicode_phrase",
        "exp_c26_unicode_phrase",
        None,
        1000,
    )?)?;

    let chunks = [
        (1u64, "step 1 模型-精度 监控开启 decoy_1"),
        (2u64, "step 2 模型/精度 校验通过 decoy_2"),
        (3u64, "step 3 模型_精度 基线对齐 decoy_3"),
        (4u64, "step 4 模型-精度 噪声输出 decoy_4"),
        (
            5u64,
            "step 5 评估结果 模型 精度 达标 REAL_UNICODE_PHRASE_HIT",
        ),
        (
            6u64,
            "step 6 model übung 精度 verified UNICODE_CASE_PHRASE_HIT",
        ),
    ];
    for (seq, text) in chunks {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1000 + seq as i64,
        })?;
    }

    let cn_hits = store.search_logs_fts(&exp.exp_id, "\"模型 精度\"", None, None, 2)?;
    assert_eq!(cn_hits.len(), 1);
    assert_eq!(cn_hits[0].seq, 5);
    assert!(cn_hits[0].content_text.contains("REAL_UNICODE_PHRASE_HIT"));

    let mixed_case_hits = store.search_logs_fts(&exp.exp_id, "\"Übung 精度\"", None, None, 2)?;
    assert_eq!(mixed_case_hits.len(), 1);
    assert_eq!(mixed_case_hits[0].seq, 6);
    assert!(
        mixed_case_hits[0]
            .content_text
            .contains("UNICODE_CASE_PHRASE_HIT")
    );
    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

#[test]
fn search_logs_fts_dual_stream_shared_seq_and_zero_seq_quoted_phrase_preserves_sr012()
-> Result<(), Box<dyn Error>> {
    use std::collections::HashSet;

    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_c26_sr012_phrase")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_c26_sr012_phrase",
        "exp_c26_sr012_phrase",
        None,
        1000,
    )?)?;

    let rows = [
        (
            0u64,
            LogStream::Stderr,
            "ZERO_SEQ_STDERR preout of memorypost fallback hit",
            true,
        ),
        (
            0u64,
            LogStream::Stdout,
            "ZERO_SEQ_STDOUT CUDA out of memory probe ok",
            false,
        ),
        (
            1u64,
            LogStream::Stdout,
            "INFO seq 1 out-of-memory guard decoy",
            false,
        ),
        (
            1u64,
            LogStream::Stderr,
            "SHARED_SEQ_1_STDERR fatal out of memory on gpu1",
            true,
        ),
        (
            2u64,
            LogStream::Stdout,
            "SHARED_SEQ_2_STDOUT worker out of memory retry",
            false,
        ),
        (
            2u64,
            LogStream::Stderr,
            "SHARED_SEQ_2_STDERR worker out of memory abort",
            true,
        ),
        (
            3u64,
            LogStream::Stdout,
            "INFO seq 3 out-of-memory guard decoy",
            false,
        ),
        (
            4u64,
            LogStream::Stdout,
            "SEQ_4_STDOUT out of memory summary",
            false,
        ),
        (
            5u64,
            LogStream::Stdout,
            "SEQ_5_STDOUT out of memory cleanup",
            false,
        ),
    ];
    for (idx, (seq, stream, text, has_fatal_trace)) in rows.into_iter().enumerate() {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace,
            content_text: text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1000 + idx as i64,
        })?;
    }

    let page1 = store.search_logs_fts(&exp.exp_id, "\"out of memory\"", None, None, 5)?;
    assert_eq!(page1.len(), 5);
    assert_eq!(
        page1.iter().map(|c| (c.stream, c.seq)).collect::<Vec<_>>(),
        vec![
            (LogStream::Stderr, 0),
            (LogStream::Stdout, 0),
            (LogStream::Stderr, 1),
            (LogStream::Stdout, 2),
            (LogStream::Stderr, 2),
        ]
    );
    assert!(page1[0].content_text.contains("ZERO_SEQ_STDERR"));
    assert!(page1[1].content_text.contains("ZERO_SEQ_STDOUT"));
    assert!(page1[2].content_text.contains("SHARED_SEQ_1_STDERR"));
    assert!(
        page1
            .iter()
            .all(|c| !c.content_text.contains("out-of-memory"))
    );
    let ids: HashSet<i64> = page1.iter().map(|c| c.chunk_id).collect();
    assert_eq!(ids.len(), page1.len());

    let page2 = store.search_logs_fts(&exp.exp_id, "\"out of memory\"", None, Some(2), 5)?;
    assert_eq!(
        page2.iter().map(|c| (c.stream, c.seq)).collect::<Vec<_>>(),
        vec![(LogStream::Stdout, 4), (LogStream::Stdout, 5)]
    );

    assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
    Ok(())
}

fn sample_artifact(
    path_rel: &str,
    change_kind: ArtifactChangeKind,
    is_text: bool,
    excerpt: Option<&str>,
) -> ArtifactEntry {
    ArtifactEntry {
        path_rel: path_rel.to_owned(),
        change_kind,
        size_bytes: 128,
        sha256: None,
        mtime_ms: Some(1_700_000_000_000),
        is_text,
        text_excerpt: excerpt.map(ToOwned::to_owned),
    }
}

#[test]
fn run_artifacts_crud_upsert_normalization_and_listing_order() -> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_artifacts_crud")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_artifacts_crud",
        "exp_artifacts_crud",
        None,
        1000,
    )?)?;

    let invalid_path = sample_artifact(
        "../escape.txt",
        ArtifactChangeKind::Created,
        true,
        Some("no"),
    );
    assert_eq!(
        store
            .record_run_artifacts(&exp.exp_id, &[invalid_path], 1100)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );

    let mut invalid_sha = sample_artifact(
        "runs/exp/sha.txt",
        ArtifactChangeKind::Present,
        true,
        Some("sha"),
    );
    invalid_sha.sha256 = Some("not-a-sha".to_owned());
    assert_eq!(
        store
            .record_run_artifacts(&exp.exp_id, &[invalid_sha], 1100)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    let long_excerpt = "\u{6c49}".repeat(40_000);
    let mut windows_entry = sample_artifact(
        "runs\\exp_01\\out.txt",
        ArtifactChangeKind::Created,
        true,
        Some(&long_excerpt),
    );
    windows_entry.mtime_ms = Some(1234);
    let binary_entry = sample_artifact(
        "runs/exp_01/weights.bin",
        ArtifactChangeKind::Created,
        false,
        Some("binary excerpt must be cleared"),
    );
    store.record_run_artifacts(&exp.exp_id, &[windows_entry, binary_entry], 2000)?;

    assert!(store.list_run_artifacts(&exp.exp_id, 0)?.is_empty());
    let listed = store.list_run_artifacts(&exp.exp_id, 1000)?;
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].path_rel, "runs/exp_01/out.txt");
    let capped = listed[0]
        .text_excerpt
        .as_deref()
        .ok_or("expected capped text excerpt")?;
    assert!(capped.len() <= MAX_ARTIFACT_EXCERPT_BYTES);
    assert_eq!(capped.chars().count(), MAX_ARTIFACT_EXCERPT_BYTES / 3);
    assert_eq!(listed[1].path_rel, "runs/exp_01/weights.bin");
    assert_eq!(listed[1].text_excerpt, None);

    let mut updated = sample_artifact(
        "runs/exp_01/out.txt",
        ArtifactChangeKind::Created,
        true,
        Some("fresh excerpt after upsert"),
    );
    updated.size_bytes = 2048;
    store.record_run_artifacts(&exp.exp_id, &[updated], 3000)?;
    let listed_after = store.list_run_artifacts(&exp.exp_id, 10)?;
    assert_eq!(listed_after.len(), 2);
    assert_eq!(listed_after[0].path_rel, "runs/exp_01/out.txt");
    assert_eq!(listed_after[0].size_bytes, 2048);
    assert_eq!(
        listed_after[0].text_excerpt.as_deref(),
        Some("fresh excerpt after upsert")
    );

    let second_same_time = sample_artifact(
        "runs/a.txt",
        ArtifactChangeKind::Modified,
        true,
        Some("alpha"),
    );
    let third_same_time = sample_artifact(
        "runs/b.txt",
        ArtifactChangeKind::Modified,
        true,
        Some("beta"),
    );
    store.record_run_artifacts(&exp.exp_id, &[third_same_time, second_same_time], 4000)?;
    let ordered = store.list_run_artifacts(&exp.exp_id, 10)?;
    assert_eq!(
        ordered
            .iter()
            .map(|entry| entry.path_rel.as_str())
            .collect::<Vec<_>>(),
        vec![
            "runs/a.txt",
            "runs/b.txt",
            "runs/exp_01/out.txt",
            "runs/exp_01/weights.bin"
        ]
    );
    let unknown_exp = ExperimentId::new("exp_missing")?;
    assert!(store.list_run_artifacts(&unknown_exp, 10)?.is_empty());
    Ok(())
}

#[test]
fn run_artifacts_fts_search_handles_symbols_paths_unicode_and_workspace_isolation()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws_a = sample_workspace("ws_search_a")?;
    let ws_b = sample_workspace("ws_search_b")?;
    store.ensure_workspace(&ws_a)?;
    store.ensure_workspace(&ws_b)?;
    let exp_a = store.create_experiment(&sample_experiment(
        "ws_search_a",
        "exp_search_a",
        None,
        1000,
    )?)?;
    let exp_b = store.create_experiment(&sample_experiment(
        "ws_search_b",
        "exp_search_b",
        None,
        1000,
    )?)?;

    let entries_a = vec![
        sample_artifact(
            "runs/out.txt",
            ArtifactChangeKind::Created,
            true,
            Some("RuntimeError: OutOfMemoryError during training"),
        ),
        sample_artifact(
            "runs/flags.txt",
            ArtifactChangeKind::Modified,
            true,
            Some("compiled with g++ flags lr=1e-4 error[E0308]"),
        ),
        sample_artifact(
            "runs/checkpoint/model.pt",
            ArtifactChangeKind::Present,
            true,
            Some("converged normally"),
        ),
        sample_artifact(
            "runs/unicode.txt",
            ArtifactChangeKind::Created,
            true,
            Some("\u{8bad}\u{7ec3}\u{8fdb}\u{5ea6} 80% done"),
        ),
    ];
    store.record_run_artifacts(&exp_a.exp_id, &entries_a, 2000)?;
    let entries_b = vec![sample_artifact(
        "runs/out.txt",
        ArtifactChangeKind::Created,
        true,
        Some("RuntimeError: OutOfMemoryError during training"),
    )];
    store.record_run_artifacts(&exp_b.exp_id, &entries_b, 2000)?;

    let camel = store.search_run_artifacts_fts(&ws_a.workspace_id, "OutOfMemory", 10)?;
    assert_eq!(camel.len(), 1);
    assert_eq!(camel[0].path_rel, "runs/out.txt");

    let symbol = store.search_run_artifacts_fts(&ws_a.workspace_id, "lr=1e-4", 10)?;
    assert_eq!(symbol.len(), 1);
    assert_eq!(symbol[0].path_rel, "runs/flags.txt");

    let cpp = store.search_run_artifacts_fts(&ws_a.workspace_id, "g++", 10)?;
    assert_eq!(cpp.len(), 1);
    assert_eq!(cpp[0].path_rel, "runs/flags.txt");

    let bracket = store.search_run_artifacts_fts(&ws_a.workspace_id, "error[E0308]", 10)?;
    assert_eq!(bracket.len(), 1);
    assert_eq!(bracket[0].path_rel, "runs/flags.txt");

    let path_only = store.search_run_artifacts_fts(&ws_a.workspace_id, "checkpoint", 10)?;
    assert_eq!(path_only.len(), 1);
    assert_eq!(path_only[0].path_rel, "runs/checkpoint/model.pt");

    let unicode = store.search_run_artifacts_fts(&ws_a.workspace_id, "\u{8fdb}\u{5ea6}", 10)?;
    assert_eq!(unicode.len(), 1);
    assert_eq!(unicode[0].path_rel, "runs/unicode.txt");

    let ws_b_hits = store.search_run_artifacts_fts(&ws_b.workspace_id, "OutOfMemory", 10)?;
    assert_eq!(ws_b_hits.len(), 1);
    assert_eq!(ws_b_hits[0].path_rel, "runs/out.txt");
    let ws_a_misses_b = store.search_run_artifacts_fts(&ws_a.workspace_id, "training", 10)?;
    assert_eq!(ws_a_misses_b.len(), 1);
    let ws_b_misses_a =
        store.search_run_artifacts_fts(&ws_b.workspace_id, "\u{8fdb}\u{5ea6}", 10)?;
    assert!(ws_b_misses_a.is_empty());

    for empty_query in ["", "   \t\n", "***", "---", "()"] {
        assert!(
            store
                .search_run_artifacts_fts(&ws_a.workspace_id, empty_query, 10)?
                .is_empty()
        );
    }
    assert!(
        store
            .search_run_artifacts_fts(&ws_a.workspace_id, "OutOfMemory", 0)?
            .is_empty()
    );

    let shared_a = sample_artifact(
        "runs/shared_a.txt",
        ArtifactChangeKind::Created,
        true,
        Some("orderprobe shared"),
    );
    let shared_b = sample_artifact(
        "runs/shared_b.txt",
        ArtifactChangeKind::Created,
        true,
        Some("orderprobe shared"),
    );
    store.record_run_artifacts(&exp_a.exp_id, &[shared_b, shared_a], 3000)?;
    let limited = store.search_run_artifacts_fts(&ws_a.workspace_id, "orderprobe", 1)?;
    assert_eq!(limited.len(), 1);
    assert_eq!(limited[0].path_rel, "runs/shared_a.txt");
    let all = store.search_run_artifacts_fts(&ws_a.workspace_id, "orderprobe", 1000)?;
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].path_rel, "runs/shared_a.txt");
    assert_eq!(all[1].path_rel, "runs/shared_b.txt");
    Ok(())
}

#[test]
fn repro_bookmarks_upsert_preserves_fields_and_workspace_isolation() -> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws_a = sample_workspace("ws_bookmarks_a")?;
    let ws_b = sample_workspace("ws_bookmarks_b")?;
    store.ensure_workspace(&ws_a)?;
    store.ensure_workspace(&ws_b)?;
    let exp_a = store.create_experiment(&sample_experiment(
        "ws_bookmarks_a",
        "exp_bookmarks_a",
        None,
        1000,
    )?)?;

    let invalid = ReproBookmark {
        workspace_id: ws_a.workspace_id.clone(),
        exp_id: None,
        kind: ReproBookmarkKind::Note,
        bookmark_key: "   ".to_owned(),
        note: None,
        payload_json: "{}".to_owned(),
        created_at_ms: 1000,
        updated_at_ms: 1000,
    };
    assert_eq!(
        store
            .upsert_repro_bookmark(&invalid)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    let mut bad_payload = invalid.clone();
    bad_payload.bookmark_key = "valid_key".to_owned();
    bad_payload.payload_json = "{not-json".to_owned();
    assert_eq!(
        store
            .upsert_repro_bookmark(&bad_payload)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    let bookmark = ReproBookmark {
        workspace_id: ws_a.workspace_id.clone(),
        exp_id: Some(exp_a.exp_id.clone()),
        kind: ReproBookmarkKind::BestRun,
        bookmark_key: "best_model".to_owned(),
        note: Some("initial note".to_owned()),
        payload_json: "{\"checkpoint\":\"model.pt\",\"step\":10}".to_owned(),
        created_at_ms: 1100,
        updated_at_ms: 1200,
    };
    let first_id = store.upsert_repro_bookmark(&bookmark)?;
    assert!(first_id > 0);
    assert!(
        store
            .list_repro_bookmarks(&ws_a.workspace_id, 0)?
            .is_empty()
    );
    assert_eq!(
        store.list_repro_bookmarks(&ws_a.workspace_id, 10)?,
        vec![bookmark.clone()]
    );
    assert!(
        store
            .list_repro_bookmarks(&ws_b.workspace_id, 10)?
            .is_empty()
    );

    let updated = ReproBookmark {
        workspace_id: ws_a.workspace_id.clone(),
        exp_id: None,
        kind: ReproBookmarkKind::BestRun,
        bookmark_key: "best_model".to_owned(),
        note: Some("updated note".to_owned()),
        payload_json: "{\"checkpoint\":\"model2.pt\"}".to_owned(),
        created_at_ms: 9999,
        updated_at_ms: 1500,
    };
    let second_id = store.upsert_repro_bookmark(&updated)?;
    assert_eq!(second_id, first_id);
    let listed = store.list_repro_bookmarks(&ws_a.workspace_id, 10)?;
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].created_at_ms, 1100);
    assert_eq!(listed[0].updated_at_ms, 1500);
    assert_eq!(listed[0].exp_id, None);
    assert_eq!(listed[0].note.as_deref(), Some("updated note"));
    assert_eq!(listed[0].payload_json, "{\"checkpoint\":\"model2.pt\"}");

    for (idx, kind) in [
        ReproBookmarkKind::Pin,
        ReproBookmarkKind::Note,
        ReproBookmarkKind::ReproBrief,
        ReproBookmarkKind::ClaimBinding,
    ]
    .into_iter()
    .enumerate()
    {
        let entry = ReproBookmark {
            workspace_id: ws_a.workspace_id.clone(),
            exp_id: Some(exp_a.exp_id.clone()),
            kind,
            bookmark_key: format!("key_{idx}"),
            note: None,
            payload_json: "{}".to_owned(),
            created_at_ms: 2000 + idx as i64,
            updated_at_ms: 2000 + idx as i64,
        };
        store.upsert_repro_bookmark(&entry)?;
    }
    let ordered = store.list_repro_bookmarks(&ws_a.workspace_id, 1000)?;
    assert_eq!(ordered.len(), 5);
    assert_eq!(
        ordered.iter().map(|entry| entry.kind).collect::<Vec<_>>(),
        vec![
            ReproBookmarkKind::ClaimBinding,
            ReproBookmarkKind::ReproBrief,
            ReproBookmarkKind::Note,
            ReproBookmarkKind::Pin,
            ReproBookmarkKind::BestRun
        ]
    );
    let clamped = store.list_repro_bookmarks(&ws_a.workspace_id, 2)?;
    assert_eq!(clamped.len(), 2);
    assert_eq!(clamped[0].kind, ReproBookmarkKind::ClaimBinding);
    assert_eq!(clamped[1].kind, ReproBookmarkKind::ReproBrief);
    Ok(())
}

#[test]
fn artifacts_and_bookmarks_cascade_with_experiments_and_workspaces() -> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("v2_cascades")?;
    let (ws_id, exp_keep_id) = {
        let store = SqliteExperimentStore::open(&temp.db_path)?;
        let ws = sample_workspace("ws_cascade")?;
        store.ensure_workspace(&ws)?;
        let exp_drop =
            store.create_experiment(&sample_experiment("ws_cascade", "exp_drop", None, 1000)?)?;
        let exp_keep =
            store.create_experiment(&sample_experiment("ws_cascade", "exp_keep", None, 1001)?)?;
        let entries = vec![sample_artifact(
            "runs/cascade.txt",
            ArtifactChangeKind::Created,
            true,
            Some("cascade token"),
        )];
        store.record_run_artifacts(&exp_drop.exp_id, &entries, 1100)?;
        store.record_run_artifacts(&exp_keep.exp_id, &entries, 1100)?;
        let bookmark = ReproBookmark {
            workspace_id: ws.workspace_id.clone(),
            exp_id: Some(exp_drop.exp_id.clone()),
            kind: ReproBookmarkKind::Pin,
            bookmark_key: "cascade_pin".to_owned(),
            note: None,
            payload_json: "{}".to_owned(),
            created_at_ms: 1200,
            updated_at_ms: 1200,
        };
        store.upsert_repro_bookmark(&bookmark)?;
        (ws.workspace_id, exp_keep.exp_id)
    };

    {
        let raw = Connection::open(&temp.db_path)?;
        raw.execute_batch("PRAGMA foreign_keys = ON;")?;
        raw.execute("DELETE FROM experiments WHERE exp_id = 'exp_drop';", [])?;
        let artifacts_left: i64 = raw.query_row(
            "SELECT COUNT(*) FROM run_artifacts WHERE exp_id = 'exp_drop';",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(artifacts_left, 0);
        raw.execute_batch(
            "INSERT INTO run_artifacts_fts(run_artifacts_fts) VALUES('integrity-check');",
        )?;
        let hits_left: i64 = raw.query_row(
            "SELECT COUNT(*) FROM run_artifacts_fts WHERE run_artifacts_fts MATCH '\"cascade\"';",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(hits_left, 1);
    }

    {
        let store = SqliteExperimentStore::open(&temp.db_path)?;
        let bookmarks = store.list_repro_bookmarks(&ws_id, 10)?;
        assert_eq!(bookmarks.len(), 1);
        assert_eq!(bookmarks[0].exp_id, None);
        assert_eq!(bookmarks[0].kind, ReproBookmarkKind::Pin);
        assert_eq!(store.list_run_artifacts(&exp_keep_id, 10)?.len(), 1);
    }

    {
        let raw = Connection::open(&temp.db_path)?;
        raw.execute_batch("PRAGMA foreign_keys = ON;")?;
        raw.execute(
            "DELETE FROM workspaces WHERE workspace_id = 'ws_cascade';",
            [],
        )?;
        let artifacts_left: i64 =
            raw.query_row("SELECT COUNT(*) FROM run_artifacts;", [], |r| r.get(0))?;
        let bookmarks_left: i64 =
            raw.query_row("SELECT COUNT(*) FROM repro_bookmarks;", [], |r| r.get(0))?;
        assert_eq!(artifacts_left, 0);
        assert_eq!(bookmarks_left, 0);
        raw.execute_batch(
            "INSERT INTO run_artifacts_fts(run_artifacts_fts) VALUES('integrity-check');",
        )?;
        let hits_left: i64 = raw.query_row(
            "SELECT COUNT(*) FROM run_artifacts_fts WHERE run_artifacts_fts MATCH '\"cascade\"';",
            [],
            |r| r.get(0),
        )?;
        assert_eq!(hits_left, 0);
    }
    Ok(())
}

#[test]
fn repro_bookmarks_reject_cross_workspace_or_missing_experiment() -> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws_a = sample_workspace("ws_guard_a")?;
    let ws_b = sample_workspace("ws_guard_b")?;
    store.ensure_workspace(&ws_a)?;
    store.ensure_workspace(&ws_b)?;
    let exp_a =
        store.create_experiment(&sample_experiment("ws_guard_a", "exp_guard_a", None, 1000)?)?;
    let exp_b =
        store.create_experiment(&sample_experiment("ws_guard_b", "exp_guard_b", None, 1001)?)?;

    let bad_initial = ReproBookmark {
        workspace_id: ws_b.workspace_id.clone(),
        exp_id: Some(exp_a.exp_id.clone()),
        kind: ReproBookmarkKind::Pin,
        bookmark_key: "cross_initial".to_owned(),
        note: Some("must not insert".to_owned()),
        payload_json: "{}".to_owned(),
        created_at_ms: 1100,
        updated_at_ms: 1200,
    };
    assert_eq!(
        store
            .upsert_repro_bookmark(&bad_initial)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert!(
        store
            .list_repro_bookmarks(&ws_b.workspace_id, 10)?
            .is_empty()
    );

    let original = ReproBookmark {
        workspace_id: ws_b.workspace_id.clone(),
        exp_id: Some(exp_b.exp_id.clone()),
        kind: ReproBookmarkKind::Pin,
        bookmark_key: "cross_initial".to_owned(),
        note: Some("keep existing row".to_owned()),
        payload_json: "{\"version\":1}".to_owned(),
        created_at_ms: 1300,
        updated_at_ms: 1400,
    };
    assert!(store.upsert_repro_bookmark(&original)? > 0);

    let bad_update = ReproBookmark {
        workspace_id: ws_b.workspace_id.clone(),
        exp_id: Some(exp_a.exp_id.clone()),
        kind: ReproBookmarkKind::Pin,
        bookmark_key: "cross_initial".to_owned(),
        note: Some("hijacked note".to_owned()),
        payload_json: "{\"version\":2}".to_owned(),
        created_at_ms: 9999,
        updated_at_ms: 1500,
    };
    assert_eq!(
        store
            .upsert_repro_bookmark(&bad_update)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert_eq!(
        store.list_repro_bookmarks(&ws_b.workspace_id, 10)?,
        vec![original.clone()]
    );

    let missing = ReproBookmark {
        workspace_id: ws_b.workspace_id.clone(),
        exp_id: Some(ExperimentId::new("exp_guard_missing")?),
        kind: ReproBookmarkKind::Note,
        bookmark_key: "missing_exp".to_owned(),
        note: None,
        payload_json: "{}".to_owned(),
        created_at_ms: 1600,
        updated_at_ms: 1700,
    };
    assert_eq!(
        store
            .upsert_repro_bookmark(&missing)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert_eq!(
        store.list_repro_bookmarks(&ws_b.workspace_id, 10)?,
        vec![original]
    );
    Ok(())
}

#[test]
fn run_artifacts_text_to_binary_upsert_clears_excerpt_and_fts() -> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("text_to_binary")?;
    let (ws_id, exp_id) = {
        let store = SqliteExperimentStore::open(&temp.db_path)?;
        let ws = sample_workspace("ws_text_binary")?;
        store.ensure_workspace(&ws)?;
        let exp = store.create_experiment(&sample_experiment(
            "ws_text_binary",
            "exp_text_binary",
            None,
            1000,
        )?)?;
        let text_entry = sample_artifact(
            "runs/convert.txt",
            ArtifactChangeKind::Created,
            true,
            Some("unique_clear_marker converged"),
        );
        store.record_run_artifacts(&exp.exp_id, &[text_entry], 2000)?;
        let hits = store.search_run_artifacts_fts(&ws.workspace_id, "unique_clear_marker", 10)?;
        assert_eq!(hits.len(), 1);

        let binary_entry = sample_artifact(
            "runs/convert.txt",
            ArtifactChangeKind::Created,
            false,
            Some("binary conversion must clear excerpt"),
        );
        store.record_run_artifacts(&exp.exp_id, &[binary_entry], 3000)?;
        (ws.workspace_id, exp.exp_id)
    };

    {
        let raw = Connection::open(&temp.db_path)?;
        raw.execute_batch("PRAGMA foreign_keys = ON;")?;
        raw.execute_batch(
            "INSERT INTO run_artifacts_fts(run_artifacts_fts) VALUES('integrity-check');",
        )?;
        let fts_hits: i64 = raw.query_row(
            "SELECT COUNT(*) FROM run_artifacts_fts WHERE run_artifacts_fts MATCH '\"unique_clear_marker\"';",
            [],
            |r| r.get(0),
        )?;
        assert_eq!(fts_hits, 0);
    }

    {
        let store = SqliteExperimentStore::open(&temp.db_path)?;
        let listed = store.list_run_artifacts(&exp_id, 10)?;
        assert_eq!(listed.len(), 1);
        assert!(!listed[0].is_text);
        assert_eq!(listed[0].text_excerpt, None);
        assert!(
            store
                .search_run_artifacts_fts(&ws_id, "unique_clear_marker", 10)?
                .is_empty()
        );
        assert!(
            store
                .search_run_artifacts_fts(&ws_id, "binary conversion", 10)?
                .is_empty()
        );
    }
    Ok(())
}

#[test]
fn run_artifacts_search_quoted_phrase_and_like_wildcards_stay_literal() -> Result<(), Box<dyn Error>>
{
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws = sample_workspace("ws_literal_search")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_literal_search",
        "exp_literal_search",
        None,
        1000,
    )?)?;

    let decoys = vec![
        sample_artifact(
            "runs/hyphen_decoy_one.txt",
            ArtifactChangeKind::Created,
            true,
            Some("INFO out-of-memory guard enabled on device 1"),
        ),
        sample_artifact(
            "runs/hyphen_decoy_two.txt",
            ArtifactChangeKind::Created,
            true,
            Some("INFO another out-of-memory guard enabled"),
        ),
    ];
    store.record_run_artifacts(&exp.exp_id, &decoys, 2000)?;
    let real = vec![sample_artifact(
        "runs/real_phrase.txt",
        ArtifactChangeKind::Created,
        true,
        Some("FATAL real out of memory event REAL_PHRASE_SENTINEL"),
    )];
    store.record_run_artifacts(&exp.exp_id, &real, 1900)?;

    let phrase_hits = store.search_run_artifacts_fts(&ws.workspace_id, "\"out of memory\"", 1)?;
    assert_eq!(phrase_hits.len(), 1);
    assert_eq!(phrase_hits[0].path_rel, "runs/real_phrase.txt");
    assert!(phrase_hits.iter().all(|hit| {
        !hit.text_excerpt
            .as_deref()
            .unwrap_or("")
            .contains("out-of-memory")
    }));

    let wildcard_decoys = vec![
        sample_artifact(
            "runs/wild_percent_decoy.txt",
            ArtifactChangeKind::Created,
            true,
            Some("progress 50X complete"),
        ),
        sample_artifact(
            "runs/wild_underscore_decoy.txt",
            ArtifactChangeKind::Created,
            true,
            Some("token axb done"),
        ),
    ];
    store.record_run_artifacts(&exp.exp_id, &wildcard_decoys, 2100)?;
    let wildcard_literals = vec![
        sample_artifact(
            "runs/wild_percent_literal.txt",
            ArtifactChangeKind::Created,
            true,
            Some("progress 50% complete"),
        ),
        sample_artifact(
            "runs/wild_underscore_literal.txt",
            ArtifactChangeKind::Created,
            true,
            Some("token a_b done"),
        ),
    ];
    store.record_run_artifacts(&exp.exp_id, &wildcard_literals, 2200)?;

    let percent_hits = store.search_run_artifacts_fts(&ws.workspace_id, "50%", 10)?;
    assert_eq!(percent_hits.len(), 1);
    assert_eq!(percent_hits[0].path_rel, "runs/wild_percent_literal.txt");
    let underscore_hits = store.search_run_artifacts_fts(&ws.workspace_id, "a_b", 10)?;
    assert_eq!(underscore_hits.len(), 1);
    assert_eq!(
        underscore_hits[0].path_rel,
        "runs/wild_underscore_literal.txt"
    );
    assert!(
        store
            .search_run_artifacts_fts(&ws.workspace_id, "%", 10)?
            .is_empty()
    );
    Ok(())
}

#[test]
fn run_artifacts_fts_query_plan_uses_virtual_table_index() -> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("artifact_query_plan")?;
    {
        let store = SqliteExperimentStore::open(&temp.db_path)?;
        let ws = sample_workspace("ws_artifact_plan")?;
        store.ensure_workspace(&ws)?;
        let exp = store.create_experiment(&sample_experiment(
            "ws_artifact_plan",
            "exp_artifact_plan",
            None,
            1000,
        )?)?;
        let entry = sample_artifact(
            "runs/plan.txt",
            ArtifactChangeKind::Created,
            true,
            Some("plan_marker indexed content"),
        );
        store.record_run_artifacts(&exp.exp_id, &[entry], 2000)?;
    }

    let raw = Connection::open(&temp.db_path)?;
    raw.execute_batch("PRAGMA foreign_keys = ON;")?;
    let sql = "\
        EXPLAIN QUERY PLAN \
        SELECT a.artifact_id, a.recorded_at_ms, a.path_rel, a.change_kind, a.size_bytes, \
               a.sha256, a.mtime_ms, a.is_text, a.text_excerpt \
        FROM run_artifacts_fts \
        INNER JOIN run_artifacts a ON a.artifact_id = run_artifacts_fts.rowid \
        INNER JOIN experiments e ON e.exp_id = a.exp_id \
        WHERE run_artifacts_fts MATCH ?1 AND e.workspace_id = ?2 \
        ORDER BY a.recorded_at_ms DESC, a.path_rel ASC, a.artifact_id DESC;";
    let mut stmt = raw.prepare(sql)?;
    let mut rows = stmt.query(rusqlite::params!["\"plan_marker\"", "ws_artifact_plan"])?;
    let mut details = Vec::new();
    while let Some(row) = rows.next()? {
        let detail: String = row.get(3)?;
        details.push(detail);
    }
    let combined = details.join(" | ");
    assert!(
        combined.contains("run_artifacts_fts") && combined.contains("VIRTUAL TABLE INDEX"),
        "expected run_artifacts_fts virtual table index plan, got: {combined}"
    );
    Ok(())
}

#[test]
fn v4_schema_objects_columns_and_migration_history_exist_on_fresh_database()
-> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("fresh_v4")?;
    let store = SqliteExperimentStore::open(&temp.db_path)?;
    assert_eq!(store.schema_version()?, 4);
    assert_eq!(SQLITE_SCHEMA_VERSION, 4);
    drop(store);

    let raw = Connection::open(&temp.db_path)?;
    raw.execute_batch("PRAGMA foreign_keys = ON;")?;
    let user_version: i64 = raw.query_row("PRAGMA user_version;", [], |row| row.get(0))?;
    assert_eq!(user_version, 4);

    let versions: Vec<i64> = {
        let mut stmt =
            raw.prepare("SELECT version FROM schema_migrations ORDER BY version ASC;")?;
        let rows = stmt.query_map([], |row| row.get(0))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        out
    };
    assert_eq!(versions, vec![1, 2, 3, 4]);

    for table in [
        "run_lineage",
        "asset_cache",
        "paper_docs",
        "paper_chunks",
        "paper_chunks_fts",
        "paper_claims",
    ] {
        let count: i64 = raw.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1;",
            [table],
            |row| row.get(0),
        )?;
        assert_eq!(count, 1, "expected table {table} in v4 schema");
    }

    for index in [
        "idx_experiments_idempotency",
        "idx_experiments_workspace_status",
        "idx_experiments_workspace_queued_fifo",
        "idx_asset_cache_sha256",
        "idx_asset_cache_last_used",
        "idx_paper_docs_workspace",
        "idx_paper_chunks_doc_kind_ordinal",
        "idx_paper_claims_doc_status",
    ] {
        let count: i64 = raw.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = ?1;",
            [index],
            |row| row.get(0),
        )?;
        assert_eq!(count, 1, "expected index {index} in v4 schema");
    }

    for trigger in ["paper_chunks_ai", "paper_chunks_ad", "paper_chunks_au"] {
        let count: i64 = raw.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger' AND name = ?1;",
            [trigger],
            |row| row.get(0),
        )?;
        assert_eq!(count, 1, "expected trigger {trigger} in v4 schema");
    }

    let columns: Vec<String> = {
        let mut stmt = raw.prepare("PRAGMA table_info(experiments);")?;
        let rows = stmt.query_map([], |row| row.get(1))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        out
    };
    assert!(columns.iter().any(|col| col == "gpu_policy"));
    assert!(columns.iter().any(|col| col == "guard_json"));

    let plan_details: Vec<String> = {
        let mut stmt = raw.prepare(
            "EXPLAIN QUERY PLAN \
             SELECT exp_id FROM experiments \
             WHERE workspace_id = 'ws_any' AND status = 'queued' \
             ORDER BY created_at_ms ASC, exp_id ASC LIMIT 10;",
        )?;
        let rows = stmt.query_map([], |row| row.get(3))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        out
    };
    let combined_plan = plan_details.join(" | ");
    assert!(
        combined_plan.contains("idx_experiments_workspace_queued_fifo"),
        "expected idx_experiments_workspace_queued_fifo in plan, got: {combined_plan}"
    );

    let integrity: String = raw.query_row("PRAGMA integrity_check;", [], |row| row.get(0))?;
    assert_eq!(integrity, "ok");
    let fk_violations: i64 = raw.query_row(
        "SELECT COUNT(*) FROM pragma_foreign_key_check;",
        [],
        |row| row.get(0),
    )?;
    assert_eq!(fk_violations, 0);
    raw.execute_batch("INSERT INTO paper_chunks_fts(paper_chunks_fts) VALUES('integrity-check');")?;
    Ok(())
}

#[test]
fn run_lineage_insert_upsert_validation_not_found_and_corrupt_json() -> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("run_lineage_crud")?;
    let store = SqliteExperimentStore::open(&temp.db_path)?;
    let ws = sample_workspace("ws_lineage")?;
    store.ensure_workspace(&ws)?;
    let exp =
        store.create_experiment(&sample_experiment("ws_lineage", "exp_lin_01", None, 1000)?)?;

    assert_eq!(store.get_run_lineage(&exp.exp_id)?, None);

    let missing_exp_id = ExperimentId::new("exp_lin_missing")?;
    let invalid_missing = RunLineage {
        exp_id: missing_exp_id.clone(),
        git_head: None,
        git_dirty: false,
        dirty_diff_sha256: None,
        diff_truncated: false,
        command_fingerprint: "   ".to_owned(),
        env_fingerprint: sha256_hex(b"env"),
        hyperparams: BTreeMap::new(),
        created_at_ms: 1100,
    };
    assert_eq!(
        store
            .record_run_lineage(&invalid_missing)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    let bad_sha = RunLineage {
        exp_id: exp.exp_id.clone(),
        git_head: Some("2c44daa9927bc09cec68ef47fea6100911e58a65".to_owned()),
        git_dirty: true,
        dirty_diff_sha256: Some("not-hex".to_owned()),
        diff_truncated: false,
        command_fingerprint: sha256_hex(b"cmd"),
        env_fingerprint: sha256_hex(b"env"),
        hyperparams: BTreeMap::new(),
        created_at_ms: 1100,
    };
    assert_eq!(
        store
            .record_run_lineage(&bad_sha)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    let valid_missing = RunLineage {
        exp_id: missing_exp_id,
        git_head: None,
        git_dirty: false,
        dirty_diff_sha256: None,
        diff_truncated: false,
        command_fingerprint: sha256_hex(b"cmd"),
        env_fingerprint: sha256_hex(b"env"),
        hyperparams: BTreeMap::new(),
        created_at_ms: 1100,
    };
    assert_eq!(
        store
            .record_run_lineage(&valid_missing)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );

    let initial = RunLineage {
        exp_id: exp.exp_id.clone(),
        git_head: None,
        git_dirty: false,
        dirty_diff_sha256: None,
        diff_truncated: false,
        command_fingerprint: sha256_hex(b"cmd-initial"),
        env_fingerprint: sha256_hex(b"env-initial"),
        hyperparams: BTreeMap::new(),
        created_at_ms: 1200,
    };
    store.record_run_lineage(&initial)?;
    assert_eq!(store.get_run_lineage(&exp.exp_id)?, Some(initial));

    let mut updated_params = BTreeMap::new();
    updated_params.insert("seed".to_owned(), "42".to_owned());
    updated_params.insert("batch_size".to_owned(), "64".to_owned());
    updated_params.insert("lr".to_owned(), "3e-4".to_owned());
    let updated = RunLineage {
        exp_id: exp.exp_id.clone(),
        git_head: Some("2c44daa9927bc09cec68ef47fea6100911e58a65".to_owned()),
        git_dirty: true,
        dirty_diff_sha256: Some(sha256_hex(b"dirty-diff-bytes")),
        diff_truncated: true,
        command_fingerprint: sha256_hex(b"cmd-updated"),
        env_fingerprint: sha256_hex(b"env-updated"),
        hyperparams: updated_params,
        created_at_ms: 1500,
    };
    store.record_run_lineage(&updated)?;
    assert_eq!(store.get_run_lineage(&exp.exp_id)?, Some(updated));
    drop(store);

    {
        let raw = Connection::open(&temp.db_path)?;
        let count: i64 =
            raw.query_row("SELECT COUNT(*) FROM run_lineage;", [], |row| row.get(0))?;
        assert_eq!(count, 1);
        let raw_json: String = raw.query_row(
            "SELECT hyperparams_json FROM run_lineage WHERE exp_id = 'exp_lin_01';",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(
            raw_json,
            "{\"batch_size\":\"64\",\"lr\":\"3e-4\",\"seed\":\"42\"}"
        );
        raw.execute(
            "UPDATE run_lineage SET hyperparams_json = '{corrupt-json' WHERE exp_id = 'exp_lin_01';",
            [],
        )?;
    }

    let reopened = SqliteExperimentStore::open(&temp.db_path)?;
    let corrupt_err = reopened
        .get_run_lineage(&exp.exp_id)
        .err()
        .ok_or("expected corrupt hyperparams_json to fail with StorageFailure")?;
    assert_eq!(corrupt_err.code(), ErrorCode::StorageFailure);
    Ok(())
}

#[test]
fn run_lineage_cascades_on_experiment_and_workspace_delete() -> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("run_lineage_cascade")?;
    let (exp_keep_id, exp_drop_id) = {
        let store = SqliteExperimentStore::open(&temp.db_path)?;
        let ws = sample_workspace("ws_lin_cascade")?;
        store.ensure_workspace(&ws)?;
        let exp_drop = store.create_experiment(&sample_experiment(
            "ws_lin_cascade",
            "exp_lin_drop",
            None,
            1000,
        )?)?;
        let exp_keep = store.create_experiment(&sample_experiment(
            "ws_lin_cascade",
            "exp_lin_keep",
            None,
            1001,
        )?)?;
        for exp_id in [&exp_drop.exp_id, &exp_keep.exp_id] {
            store.record_run_lineage(&RunLineage {
                exp_id: exp_id.clone(),
                git_head: Some("2c44daa9927bc09cec68ef47fea6100911e58a65".to_owned()),
                git_dirty: false,
                dirty_diff_sha256: None,
                diff_truncated: false,
                command_fingerprint: sha256_hex(exp_id.as_str().as_bytes()),
                env_fingerprint: sha256_hex(b"env"),
                hyperparams: BTreeMap::new(),
                created_at_ms: 1100,
            })?;
        }
        (exp_keep.exp_id, exp_drop.exp_id)
    };

    {
        let raw = Connection::open(&temp.db_path)?;
        raw.execute_batch("PRAGMA foreign_keys = ON;")?;
        raw.execute(
            "DELETE FROM experiments WHERE exp_id = ?1;",
            [exp_drop_id.as_str()],
        )?;
        let remaining: i64 =
            raw.query_row("SELECT COUNT(*) FROM run_lineage;", [], |row| row.get(0))?;
        assert_eq!(remaining, 1);
    }

    {
        let store = SqliteExperimentStore::open(&temp.db_path)?;
        assert_eq!(store.get_run_lineage(&exp_drop_id)?, None);
        assert!(store.get_run_lineage(&exp_keep_id)?.is_some());
    }

    {
        let raw = Connection::open(&temp.db_path)?;
        raw.execute_batch("PRAGMA foreign_keys = ON;")?;
        raw.execute(
            "DELETE FROM workspaces WHERE workspace_id = 'ws_lin_cascade';",
            [],
        )?;
        let remaining: i64 =
            raw.query_row("SELECT COUNT(*) FROM run_lineage;", [], |row| row.get(0))?;
        assert_eq!(remaining, 0);
    }
    Ok(())
}

#[test]
fn list_queued_experiments_enforces_fifo_tie_break_status_filter_isolation_and_limit()
-> Result<(), Box<dyn Error>> {
    let store = SqliteExperimentStore::open_in_memory()?;
    let ws_a = sample_workspace("ws_fifo_a")?;
    let ws_b = sample_workspace("ws_fifo_b")?;
    store.ensure_workspace(&ws_a)?;
    store.ensure_workspace(&ws_b)?;

    let exp_t2_b =
        store.create_experiment(&sample_experiment("ws_fifo_a", "exp_b_tie", None, 2000)?)?;
    let exp_t3 =
        store.create_experiment(&sample_experiment("ws_fifo_a", "exp_c_late", None, 3000)?)?;
    let exp_t1 =
        store.create_experiment(&sample_experiment("ws_fifo_a", "exp_z_early", None, 1000)?)?;
    let exp_t2_a =
        store.create_experiment(&sample_experiment("ws_fifo_a", "exp_a_tie", None, 2000)?)?;

    let exp_running =
        store.create_experiment(&sample_experiment("ws_fifo_a", "exp_running", None, 900)?)?;
    let exp_succeeded =
        store.create_experiment(&sample_experiment("ws_fifo_a", "exp_succeeded", None, 910)?)?;
    let exp_failed =
        store.create_experiment(&sample_experiment("ws_fifo_a", "exp_failed", None, 920)?)?;
    let exp_cancelled =
        store.create_experiment(&sample_experiment("ws_fifo_a", "exp_cancelled", None, 930)?)?;
    let exp_timed_out =
        store.create_experiment(&sample_experiment("ws_fifo_a", "exp_timed_out", None, 940)?)?;
    let exp_orphaned =
        store.create_experiment(&sample_experiment("ws_fifo_a", "exp_orphaned", None, 950)?)?;

    for id in [
        &exp_running.exp_id,
        &exp_succeeded.exp_id,
        &exp_failed.exp_id,
        &exp_timed_out.exp_id,
        &exp_orphaned.exp_id,
    ] {
        store.transition_status(&StatusTransition {
            exp_id: id.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Running,
            reason: "started".to_owned(),
            exit_code: None,
            os_pid: Some(1234),
            now_ms: 4000,
        })?;
    }
    store.transition_status(&StatusTransition {
        exp_id: exp_succeeded.exp_id.clone(),
        expected_from: ExperimentStatus::Running,
        to_status: ExperimentStatus::Succeeded,
        reason: "ok".to_owned(),
        exit_code: Some(0),
        os_pid: None,
        now_ms: 4100,
    })?;
    store.transition_status(&StatusTransition {
        exp_id: exp_failed.exp_id.clone(),
        expected_from: ExperimentStatus::Running,
        to_status: ExperimentStatus::Failed,
        reason: "err".to_owned(),
        exit_code: Some(1),
        os_pid: None,
        now_ms: 4100,
    })?;
    store.transition_status(&StatusTransition {
        exp_id: exp_cancelled.exp_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Cancelled,
        reason: "cancel".to_owned(),
        exit_code: None,
        os_pid: None,
        now_ms: 4100,
    })?;
    store.transition_status(&StatusTransition {
        exp_id: exp_timed_out.exp_id.clone(),
        expected_from: ExperimentStatus::Running,
        to_status: ExperimentStatus::TimedOut,
        reason: "timeout".to_owned(),
        exit_code: None,
        os_pid: None,
        now_ms: 4100,
    })?;
    store.transition_status(&StatusTransition {
        exp_id: exp_orphaned.exp_id.clone(),
        expected_from: ExperimentStatus::Running,
        to_status: ExperimentStatus::Orphaned,
        reason: "orphan".to_owned(),
        exit_code: None,
        os_pid: None,
        now_ms: 4100,
    })?;

    let exp_ws_b =
        store.create_experiment(&sample_experiment("ws_fifo_b", "exp_ws_b_q1", None, 500)?)?;

    assert!(
        store
            .list_queued_experiments(&ws_a.workspace_id, 0)?
            .is_empty()
    );

    let all_a = store.list_queued_experiments(&ws_a.workspace_id, 10)?;
    assert_eq!(
        all_a
            .iter()
            .map(|row| row.exp_id.as_str())
            .collect::<Vec<_>>(),
        vec!["exp_z_early", "exp_a_tie", "exp_b_tie", "exp_c_late"]
    );
    assert_eq!(all_a[0], exp_t1);
    assert_eq!(all_a[1], exp_t2_a);
    assert_eq!(all_a[2], exp_t2_b);
    assert_eq!(all_a[3], exp_t3);

    let limited = store.list_queued_experiments(&ws_a.workspace_id, 2)?;
    assert_eq!(
        limited
            .iter()
            .map(|row| row.exp_id.as_str())
            .collect::<Vec<_>>(),
        vec!["exp_z_early", "exp_a_tie"]
    );

    let all_b = store.list_queued_experiments(&ws_b.workspace_id, 10)?;
    assert_eq!(all_b, vec![exp_ws_b]);

    store.transition_status(&StatusTransition {
        exp_id: exp_t1.exp_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Running,
        reason: "dequeued".to_owned(),
        exit_code: None,
        os_pid: Some(5555),
        now_ms: 5000,
    })?;
    let after_dequeue = store.list_queued_experiments(&ws_a.workspace_id, 10)?;
    assert_eq!(
        after_dequeue
            .iter()
            .map(|row| row.exp_id.as_str())
            .collect::<Vec<_>>(),
        vec!["exp_a_tie", "exp_b_tie", "exp_c_late"]
    );
    Ok(())
}

#[test]
fn list_queued_experiments_query_plan_uses_partial_fifo_index() -> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("queued_fifo_plan")?;
    {
        let store = SqliteExperimentStore::open(&temp.db_path)?;
        let ws = sample_workspace("ws_fifo_plan")?;
        store.ensure_workspace(&ws)?;
        store.create_experiment(&sample_experiment("ws_fifo_plan", "exp_q1", None, 1000)?)?;
    }

    let raw = Connection::open(&temp.db_path)?;
    raw.execute_batch("PRAGMA foreign_keys = ON;")?;
    let sql = "\
        EXPLAIN QUERY PLAN \
        SELECT exp_id, workspace_id, name, idempotency_key, command_json, cwd_rel, env_json, \
               target_spec_json, timeout_secs, status, exit_code, os_pid, attempt_number, \
               parent_exp_id, recovery_count, created_at_ms, started_at_ms, finished_at_ms, updated_at_ms \
        FROM experiments \
        WHERE workspace_id = ?1 AND status = 'queued' \
        ORDER BY created_at_ms ASC, exp_id ASC \
        LIMIT ?2;";
    let mut stmt = raw.prepare(sql)?;
    let mut rows = stmt.query(rusqlite::params!["ws_fifo_plan", 10i64])?;
    let mut details = Vec::new();
    while let Some(row) = rows.next()? {
        let detail: String = row.get(3)?;
        details.push(detail);
    }
    let combined = details.join(" | ");
    assert!(
        combined.contains("idx_experiments_workspace_queued_fifo"),
        "expected partial FIFO index in query plan, got: {combined}"
    );
    assert!(
        !combined.contains("TEMP B-TREE"),
        "expected index order without temp B-tree sort, got: {combined}"
    );
    Ok(())
}

#[test]
fn experiment_gpu_policy_crud_roundtrip_validation_not_found_and_corrupt_rows()
-> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("gpu_policy_crud")?;
    let store = SqliteExperimentStore::open(&temp.db_path)?;
    let ws = sample_workspace("ws_gpu_policy")?;
    store.ensure_workspace(&ws)?;
    let exp = store.create_experiment(&sample_experiment(
        "ws_gpu_policy",
        "exp_gpu_01",
        None,
        1000,
    )?)?;

    assert_eq!(store.get_experiment_gpu_policy(&exp.exp_id)?, None);
    store.set_experiment_gpu_policy(&exp.exp_id, None)?;
    assert_eq!(store.get_experiment_gpu_policy(&exp.exp_id)?, None);

    let variants = [
        GpuPolicy::Auto,
        GpuPolicy::None,
        GpuPolicy::Pin { index: 2 },
        GpuPolicy::MinVramMb { mb: 16384 },
    ];
    for policy in variants {
        store.set_experiment_gpu_policy(&exp.exp_id, Some(&policy))?;
        assert_eq!(store.get_experiment_gpu_policy(&exp.exp_id)?, Some(policy));
    }

    let invalid_policy = GpuPolicy::MinVramMb { mb: 0 };
    assert_eq!(
        store
            .set_experiment_gpu_policy(&exp.exp_id, Some(&invalid_policy))
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert_eq!(
        store.get_experiment_gpu_policy(&exp.exp_id)?,
        Some(GpuPolicy::MinVramMb { mb: 16384 })
    );

    let missing_id = ExperimentId::new("exp_gpu_missing")?;
    assert_eq!(
        store
            .get_experiment_gpu_policy(&missing_id)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        store
            .set_experiment_gpu_policy(&missing_id, Some(&GpuPolicy::Auto))
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        store
            .set_experiment_gpu_policy(&missing_id, None)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        store
            .set_experiment_gpu_policy(&missing_id, Some(&invalid_policy))
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    store.set_experiment_gpu_policy(&exp.exp_id, None)?;
    assert_eq!(store.get_experiment_gpu_policy(&exp.exp_id)?, None);
    drop(store);

    {
        let raw = Connection::open(&temp.db_path)?;
        let stored_null: Option<String> = raw.query_row(
            "SELECT gpu_policy FROM experiments WHERE exp_id = 'exp_gpu_01';",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(stored_null, None);

        raw.execute(
            "UPDATE experiments SET gpu_policy = '{corrupt-gpu-policy' WHERE exp_id = 'exp_gpu_01';",
            [],
        )?;
    }
    {
        let reopened = SqliteExperimentStore::open(&temp.db_path)?;
        let err = reopened
            .get_experiment_gpu_policy(&exp.exp_id)
            .err()
            .ok_or("expected malformed gpu_policy JSON to return StorageFailure")?;
        assert_eq!(err.code(), ErrorCode::StorageFailure);
    }

    {
        let raw = Connection::open(&temp.db_path)?;
        raw.execute(
            "UPDATE experiments SET gpu_policy = '{\"mode\":\"min_vram_mb\",\"mb\":0}' WHERE exp_id = 'exp_gpu_01';",
            [],
        )?;
    }
    {
        let reopened = SqliteExperimentStore::open(&temp.db_path)?;
        let err = reopened
            .get_experiment_gpu_policy(&exp.exp_id)
            .err()
            .ok_or("expected invalid stored gpu_policy to return StorageFailure")?;
        assert_eq!(err.code(), ErrorCode::StorageFailure);
    }
    Ok(())
}

#[test]
fn experiment_guard_crud_roundtrip_validation_not_found_and_corrupt_rows()
-> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("guard_crud")?;
    let store = SqliteExperimentStore::open(&temp.db_path)?;
    let ws = sample_workspace("ws_guard")?;
    store.ensure_workspace(&ws)?;
    let exp =
        store.create_experiment(&sample_experiment("ws_guard", "exp_guard_01", None, 1000)?)?;

    assert_eq!(store.get_experiment_guard(&exp.exp_id)?, None);
    store.set_experiment_guard(&exp.exp_id, None)?;
    assert_eq!(store.get_experiment_guard(&exp.exp_id)?, None);

    let min_guard = EarlyStopGuard {
        target_metric: "val_loss".to_owned(),
        goal: GuardGoal::Min,
        threshold: 0.125,
        patience_steps: 12,
        plateau_epsilon: 5e-4,
        nan_patience: 3,
        min_warmup_steps: None,
    };
    store.set_experiment_guard(&exp.exp_id, Some(&min_guard))?;
    assert_eq!(store.get_experiment_guard(&exp.exp_id)?, Some(min_guard));

    let max_guard = EarlyStopGuard {
        target_metric: "eval_f1".to_owned(),
        goal: GuardGoal::Max,
        threshold: 0.92,
        patience_steps: 8,
        plateau_epsilon: 1e-3,
        nan_patience: 4,
        min_warmup_steps: None,
    };
    store.set_experiment_guard(&exp.exp_id, Some(&max_guard))?;
    assert_eq!(
        store.get_experiment_guard(&exp.exp_id)?,
        Some(max_guard.clone())
    );

    let invalid_guards = [
        EarlyStopGuard {
            target_metric: "   ".to_owned(),
            ..max_guard.clone()
        },
        EarlyStopGuard {
            target_metric: "loss\n".to_owned(),
            ..max_guard.clone()
        },
        EarlyStopGuard {
            threshold: f64::NAN,
            ..max_guard.clone()
        },
        EarlyStopGuard {
            threshold: f64::INFINITY,
            ..max_guard.clone()
        },
        EarlyStopGuard {
            plateau_epsilon: -1e-4,
            ..max_guard.clone()
        },
        EarlyStopGuard {
            plateau_epsilon: f64::NAN,
            ..max_guard.clone()
        },
        EarlyStopGuard {
            patience_steps: 0,
            ..max_guard.clone()
        },
        EarlyStopGuard {
            nan_patience: 0,
            ..max_guard.clone()
        },
    ];
    for invalid in &invalid_guards {
        assert_eq!(
            store
                .set_experiment_guard(&exp.exp_id, Some(invalid))
                .err()
                .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
        assert_eq!(
            store.get_experiment_guard(&exp.exp_id)?,
            Some(max_guard.clone())
        );
    }

    let missing_id = ExperimentId::new("exp_guard_missing")?;
    assert_eq!(
        store
            .get_experiment_guard(&missing_id)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        store
            .set_experiment_guard(&missing_id, Some(&max_guard))
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        store
            .set_experiment_guard(&missing_id, None)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        store
            .set_experiment_guard(&missing_id, Some(&invalid_guards[0]))
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    store.set_experiment_guard(&exp.exp_id, None)?;
    assert_eq!(store.get_experiment_guard(&exp.exp_id)?, None);
    drop(store);

    {
        let raw = Connection::open(&temp.db_path)?;
        let stored_null: Option<String> = raw.query_row(
            "SELECT guard_json FROM experiments WHERE exp_id = 'exp_guard_01';",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(stored_null, None);

        raw.execute(
            "UPDATE experiments SET guard_json = '{corrupt-guard' WHERE exp_id = 'exp_guard_01';",
            [],
        )?;
    }
    {
        let reopened = SqliteExperimentStore::open(&temp.db_path)?;
        let err = reopened
            .get_experiment_guard(&exp.exp_id)
            .err()
            .ok_or("expected malformed guard_json to return StorageFailure")?;
        assert_eq!(err.code(), ErrorCode::StorageFailure);
    }

    for invalid_json in [
        "{\"target_metric\":\"   \",\"goal\":\"min\",\"threshold\":0.2}",
        "{\"target_metric\":\"loss\",\"goal\":\"min\",\"threshold\":0.2,\"patience_steps\":0}",
    ] {
        {
            let raw = Connection::open(&temp.db_path)?;
            raw.execute(
                "UPDATE experiments SET guard_json = ?1 WHERE exp_id = 'exp_guard_01';",
                [invalid_json],
            )?;
        }
        let reopened = SqliteExperimentStore::open(&temp.db_path)?;
        let err = reopened
            .get_experiment_guard(&exp.exp_id)
            .err()
            .ok_or("expected invalid stored guard_json to return StorageFailure")?;
        assert_eq!(err.code(), ErrorCode::StorageFailure);
    }
    Ok(())
}

#[test]
fn experiment_gpu_policy_and_guard_persist_across_reopen_without_mutating_other_columns()
-> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("policy_guard_reopen")?;
    let exp_id = ExperimentId::new("exp_reopen_01")?;
    let policy = GpuPolicy::Pin { index: 2 };
    let guard = EarlyStopGuard {
        target_metric: "total_loss".to_owned(),
        goal: GuardGoal::Min,
        threshold: 0.25,
        patience_steps: 15,
        plateau_epsilon: 1e-4,
        nan_patience: 5,
        min_warmup_steps: None,
    };

    let before = {
        let store = SqliteExperimentStore::open(&temp.db_path)?;
        let ws = sample_workspace("ws_reopen_pg")?;
        store.ensure_workspace(&ws)?;
        let created = store.create_experiment(&sample_experiment(
            "ws_reopen_pg",
            "exp_reopen_01",
            None,
            1000,
        )?)?;
        let snapshot = store
            .get_experiment(&created.exp_id)?
            .ok_or("missing created experiment")?;

        store.set_experiment_gpu_policy(&exp_id, Some(&policy))?;
        assert_eq!(store.get_experiment_gpu_policy(&exp_id)?, Some(policy));
        assert_eq!(store.get_experiment_guard(&exp_id)?, None);
        assert_eq!(store.get_experiment(&exp_id)?, Some(snapshot.clone()));

        store.set_experiment_guard(&exp_id, Some(&guard))?;
        assert_eq!(store.get_experiment_gpu_policy(&exp_id)?, Some(policy));
        assert_eq!(store.get_experiment_guard(&exp_id)?, Some(guard.clone()));
        assert_eq!(store.get_experiment(&exp_id)?, Some(snapshot.clone()));
        snapshot
    };

    {
        let reopened = SqliteExperimentStore::open(&temp.db_path)?;
        assert_eq!(reopened.get_experiment_gpu_policy(&exp_id)?, Some(policy));
        assert_eq!(reopened.get_experiment_guard(&exp_id)?, Some(guard.clone()));
        assert_eq!(reopened.get_experiment(&exp_id)?, Some(before.clone()));

        reopened.set_experiment_gpu_policy(&exp_id, None)?;
        assert_eq!(reopened.get_experiment_gpu_policy(&exp_id)?, None);
        assert_eq!(reopened.get_experiment_guard(&exp_id)?, Some(guard.clone()));
        assert_eq!(reopened.get_experiment(&exp_id)?, Some(before.clone()));
    }

    {
        let reopened = SqliteExperimentStore::open(&temp.db_path)?;
        assert_eq!(reopened.get_experiment_gpu_policy(&exp_id)?, None);
        assert_eq!(reopened.get_experiment_guard(&exp_id)?, Some(guard));
        assert_eq!(reopened.get_experiment(&exp_id)?, Some(before.clone()));

        reopened.set_experiment_guard(&exp_id, None)?;
    }

    {
        let reopened = SqliteExperimentStore::open(&temp.db_path)?;
        assert_eq!(reopened.get_experiment_gpu_policy(&exp_id)?, None);
        assert_eq!(reopened.get_experiment_guard(&exp_id)?, None);
        assert_eq!(reopened.get_experiment(&exp_id)?, Some(before));
    }
    Ok(())
}

#[test]
fn asset_cache_upsert_get_update_and_validation_rules() -> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("asset_cache_crud")?;
    let store = SqliteExperimentStore::open(&temp.db_path)?;

    assert_eq!(store.get_asset_cache("asset_missing")?, None);

    let initial = AssetCacheRecord {
        asset_id: "asset_bert_base".to_owned(),
        source_url: "https://huggingface.co/bert/model.safetensors".to_owned(),
        sha256: sha256_hex(b"bert-v1"),
        size_bytes: 42_000,
        cache_path: ".siftrun/cache/asset_bert_base".to_owned(),
        created_at_ms: 1_700_000_001_000,
        last_used_at_ms: 1_700_000_001_000,
    };
    store.upsert_asset_cache(&initial)?;
    assert_eq!(
        store.get_asset_cache("asset_bert_base")?,
        Some(initial.clone())
    );

    let updated = AssetCacheRecord {
        asset_id: "asset_bert_base".to_owned(),
        source_url: "https://huggingface.co/bert/model-v2.safetensors".to_owned(),
        sha256: sha256_hex(b"bert-v2"),
        size_bytes: 84_000,
        cache_path: ".siftrun/cache/asset_bert_base_v2".to_owned(),
        created_at_ms: 9_999_999_999_999,
        last_used_at_ms: 1_700_000_005_000,
    };
    store.upsert_asset_cache(&updated)?;

    let fetched = store
        .get_asset_cache("asset_bert_base")?
        .ok_or("expected updated asset_cache row")?;
    assert_eq!(fetched.source_url, updated.source_url);
    assert_eq!(fetched.sha256, updated.sha256);
    assert_eq!(fetched.size_bytes, 84_000);
    assert_eq!(fetched.cache_path, updated.cache_path);
    assert_eq!(fetched.created_at_ms, initial.created_at_ms);
    assert_eq!(fetched.last_used_at_ms, 1_700_000_005_000);

    let zero_and_max = [
        AssetCacheRecord {
            asset_id: "asset_zero".to_owned(),
            size_bytes: 0,
            ..initial.clone()
        },
        AssetCacheRecord {
            asset_id: "asset_max_i64".to_owned(),
            size_bytes: i64::MAX as u64,
            ..initial.clone()
        },
    ];
    for record in &zero_and_max {
        store.upsert_asset_cache(record)?;
        assert_eq!(
            store.get_asset_cache(&record.asset_id)?,
            Some(record.clone())
        );
    }

    let invalid_records = [
        AssetCacheRecord {
            asset_id: "   ".to_owned(),
            ..initial.clone()
        },
        AssetCacheRecord {
            source_url: "".to_owned(),
            ..initial.clone()
        },
        AssetCacheRecord {
            sha256: " \t ".to_owned(),
            ..initial.clone()
        },
        AssetCacheRecord {
            cache_path: "".to_owned(),
            ..initial.clone()
        },
        AssetCacheRecord {
            asset_id: "asset_overflow".to_owned(),
            size_bytes: u64::MAX,
            ..initial.clone()
        },
        AssetCacheRecord {
            asset_id: "asset_overflow_edge".to_owned(),
            size_bytes: (i64::MAX as u64) + 1,
            ..initial
        },
    ];
    for bad in &invalid_records {
        assert_eq!(
            store.upsert_asset_cache(bad).err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput),
            "expected InvalidInput for invalid asset_cache record: {bad:?}"
        );
    }
    assert_eq!(store.get_asset_cache("asset_overflow")?, None);
    Ok(())
}

#[test]
fn paper_docs_chunks_claims_crud_isolation_reimport_and_validation() -> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("paper_crud")?;
    let store = SqliteExperimentStore::open(&temp.db_path)?;

    let ws_a = sample_workspace("ws_paper_a")?;
    let ws_b = sample_workspace("ws_paper_b")?;
    store.ensure_workspace(&ws_a)?;
    store.ensure_workspace(&ws_b)?;

    let doc_a = PaperDocRecord {
        doc_id: "paper_alpha".to_owned(),
        workspace_id: ws_a.workspace_id.clone(),
        source_kind: PaperSourceKind::LocalTex,
        source_ref: "papers/alpha.tex".to_owned(),
        title: Some("Alpha Optimization".to_owned()),
        source_sha256: sha256_hex(b"alpha-v1"),
        chunk_count: 99,
        claim_count: 99,
        imported_at_ms: 2000,
    };
    let chunks_a = vec![
        PaperChunkRecord {
            chunk_id: "alpha_sec_2".to_owned(),
            doc_id: "paper_alpha".to_owned(),
            kind: PaperChunkKind::Section,
            ordinal: 1,
            label: Some("sec:method".to_owned()),
            title: "Method".to_owned(),
            content: "Legacy obsolete_token_v1 gradient scheme".to_owned(),
            source_file: Some("alpha.tex".to_owned()),
            line_start: Some(30),
        },
        PaperChunkRecord {
            chunk_id: "alpha_sec_1".to_owned(),
            doc_id: "paper_alpha".to_owned(),
            kind: PaperChunkKind::Section,
            ordinal: 0,
            label: Some("sec:intro".to_owned()),
            title: "Introduction".to_owned(),
            content: "We study optimization stability.".to_owned(),
            source_file: Some("alpha.tex".to_owned()),
            line_start: Some(10),
        },
        PaperChunkRecord {
            chunk_id: "alpha_tab_1".to_owned(),
            doc_id: "paper_alpha".to_owned(),
            kind: PaperChunkKind::Table,
            ordinal: 1,
            label: Some("tab:main".to_owned()),
            title: "Main Results".to_owned(),
            content: "Ours achieves 94.1 accuracy".to_owned(),
            source_file: Some("alpha.tex".to_owned()),
            line_start: Some(90),
        },
    ];
    let claims_a = vec![
        PaperClaimRecord {
            claim_id: "claim_z".to_owned(),
            doc_id: "paper_alpha".to_owned(),
            table_id: "tab:2".to_owned(),
            method_label: "Baseline".to_owned(),
            metric_name: "loss".to_owned(),
            goal: GuardGoal::Min,
            expected_value: 0.41,
            tolerance: Some(0.02),
            unit: None,
            dataset: Some("WikiText".to_owned()),
            status: PaperClaimStatus::Unverified,
        },
        PaperClaimRecord {
            claim_id: "claim_a".to_owned(),
            doc_id: "paper_alpha".to_owned(),
            table_id: "tab:1".to_owned(),
            method_label: "Ours".to_owned(),
            metric_name: "acc".to_owned(),
            goal: GuardGoal::Max,
            expected_value: 94.1,
            tolerance: Some(0.0),
            unit: Some("%".to_owned()),
            dataset: Some("ImageNet".to_owned()),
            status: PaperClaimStatus::Unverified,
        },
    ];

    let missing_ws_doc = PaperDocRecord {
        workspace_id: WorkspaceId::new("ws_missing_paper")?,
        ..doc_a.clone()
    };
    assert_eq!(
        store
            .replace_paper_doc_and_contents(&missing_ws_doc, &chunks_a, &claims_a)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );

    store.replace_paper_doc_and_contents(&doc_a, &chunks_a, &claims_a)?;

    let stored_a = store
        .get_paper_doc(&ws_a.workspace_id, "paper_alpha")?
        .ok_or("expected paper_alpha in ws_a")?;
    assert_eq!(stored_a.chunk_count, 3);
    assert_eq!(stored_a.claim_count, 2);
    assert_eq!(
        store.get_paper_doc(&ws_b.workspace_id, "paper_alpha")?,
        None
    );

    let doc_a2 = PaperDocRecord {
        doc_id: "paper_beta".to_owned(),
        workspace_id: ws_a.workspace_id.clone(),
        source_kind: PaperSourceKind::LocalTarGz,
        source_ref: "papers/beta.tar.gz".to_owned(),
        title: None,
        source_sha256: sha256_hex(b"beta"),
        chunk_count: 0,
        claim_count: 0,
        imported_at_ms: 2000,
    };
    let doc_a3 = PaperDocRecord {
        doc_id: "paper_gamma".to_owned(),
        workspace_id: ws_a.workspace_id.clone(),
        source_kind: PaperSourceKind::Arxiv,
        source_ref: "2401.12345".to_owned(),
        title: Some("Gamma".to_owned()),
        source_sha256: sha256_hex(b"gamma"),
        chunk_count: 0,
        claim_count: 0,
        imported_at_ms: 3000,
    };
    store.replace_paper_doc_and_contents(&doc_a2, &[], &[])?;
    store.replace_paper_doc_and_contents(&doc_a3, &[], &[])?;

    let listed_docs = store.list_paper_docs(&ws_a.workspace_id)?;
    assert_eq!(
        listed_docs
            .iter()
            .map(|d| d.doc_id.as_str())
            .collect::<Vec<_>>(),
        vec!["paper_gamma", "paper_alpha", "paper_beta"]
    );
    assert!(store.list_paper_docs(&ws_b.workspace_id)?.is_empty());

    let cross_ws_attempt = PaperDocRecord {
        workspace_id: ws_b.workspace_id.clone(),
        ..doc_a.clone()
    };
    let cross_err = store
        .replace_paper_doc_and_contents(&cross_ws_attempt, &[], &[])
        .err()
        .ok_or("expected cross-workspace overwrite rejection")?;
    assert_eq!(cross_err.code(), ErrorCode::InvalidInput);
    assert!(cross_err.to_string().contains("another workspace"));
    assert_eq!(store.list_paper_chunks("paper_alpha", None, 10)?.len(), 3);

    assert!(store.list_paper_chunks("paper_alpha", None, 0)?.is_empty());
    let all_chunks = store.list_paper_chunks("paper_alpha", None, 10)?;
    assert_eq!(
        all_chunks
            .iter()
            .map(|c| c.chunk_id.as_str())
            .collect::<Vec<_>>(),
        vec!["alpha_sec_1", "alpha_sec_2", "alpha_tab_1"]
    );
    let only_tables = store.list_paper_chunks("paper_alpha", Some(PaperChunkKind::Table), 10)?;
    assert_eq!(only_tables.len(), 1);
    assert_eq!(only_tables[0].chunk_id, "alpha_tab_1");

    assert!(store.list_paper_claims("paper_alpha", 0)?.is_empty());
    let listed_claims = store.list_paper_claims("paper_alpha", 10)?;
    assert_eq!(
        listed_claims
            .iter()
            .map(|c| c.claim_id.as_str())
            .collect::<Vec<_>>(),
        vec!["claim_a", "claim_z"]
    );

    store.update_paper_claim_status("claim_a", PaperClaimStatus::Verified)?;
    store.update_paper_claim_status("claim_z", PaperClaimStatus::Failed)?;
    let updated_claims = store.list_paper_claims("paper_alpha", 10)?;
    assert_eq!(updated_claims[0].status, PaperClaimStatus::Verified);
    assert_eq!(updated_claims[1].status, PaperClaimStatus::Failed);
    assert_eq!(
        store
            .update_paper_claim_status("claim_missing", PaperClaimStatus::Verified)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );

    let bad_chunk_doc = vec![PaperChunkRecord {
        doc_id: "other_doc".to_owned(),
        ..chunks_a[0].clone()
    }];
    assert_eq!(
        store
            .replace_paper_doc_and_contents(&doc_a, &bad_chunk_doc, &[])
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_claim = vec![PaperClaimRecord {
            expected_value: bad_val,
            ..claims_a[0].clone()
        }];
        assert_eq!(
            store
                .replace_paper_doc_and_contents(&doc_a, &[], &bad_claim)
                .err()
                .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
    }
    for bad_tol in [Some(-0.01), Some(f64::NAN), Some(f64::INFINITY)] {
        let bad_claim = vec![PaperClaimRecord {
            tolerance: bad_tol,
            ..claims_a[0].clone()
        }];
        assert_eq!(
            store
                .replace_paper_doc_and_contents(&doc_a, &[], &bad_claim)
                .err()
                .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
    }

    assert_eq!(
        store
            .search_paper_chunks_fts("paper_alpha", "obsolete_token_v1", 10)?
            .len(),
        1
    );

    let reimport_doc = PaperDocRecord {
        title: Some("Alpha Optimization v2".to_owned()),
        source_sha256: sha256_hex(b"alpha-v2"),
        imported_at_ms: 4000,
        ..doc_a
    };
    let reimport_chunks = vec![PaperChunkRecord {
        chunk_id: "alpha_v2_chunk".to_owned(),
        doc_id: "paper_alpha".to_owned(),
        kind: PaperChunkKind::Section,
        ordinal: 0,
        label: Some("sec:v2".to_owned()),
        title: "Updated Method".to_owned(),
        content: "Fresh replacement_token_v2 description".to_owned(),
        source_file: Some("alpha.tex".to_owned()),
        line_start: Some(12),
    }];
    let reimport_claims = vec![PaperClaimRecord {
        claim_id: "claim_v2".to_owned(),
        doc_id: "paper_alpha".to_owned(),
        table_id: "tab:v2".to_owned(),
        method_label: "OursV2".to_owned(),
        metric_name: "f1".to_owned(),
        goal: GuardGoal::Max,
        expected_value: 0.96,
        tolerance: Some(0.01),
        unit: None,
        dataset: None,
        status: PaperClaimStatus::Unverified,
    }];
    store.replace_paper_doc_and_contents(&reimport_doc, &reimport_chunks, &reimport_claims)?;

    let reloaded_doc = store
        .get_paper_doc(&ws_a.workspace_id, "paper_alpha")?
        .ok_or("expected re-imported paper_alpha")?;
    assert_eq!(reloaded_doc.chunk_count, 1);
    assert_eq!(reloaded_doc.claim_count, 1);
    assert_eq!(reloaded_doc.title.as_deref(), Some("Alpha Optimization v2"));
    assert_eq!(
        store.list_paper_chunks("paper_alpha", None, 10)?,
        reimport_chunks
    );
    assert_eq!(store.list_paper_claims("paper_alpha", 10)?, reimport_claims);
    assert!(
        store
            .search_paper_chunks_fts("paper_alpha", "obsolete_token_v1", 10)?
            .is_empty()
    );
    assert_eq!(
        store
            .search_paper_chunks_fts("paper_alpha", "replacement_token_v2", 10)?
            .len(),
        1
    );
    drop(store);

    let raw = Connection::open(&temp.db_path)?;
    raw.execute_batch("INSERT INTO paper_chunks_fts(paper_chunks_fts) VALUES('integrity-check');")?;
    let orphan_hits: i64 = raw.query_row(
        "SELECT COUNT(*) FROM paper_chunks_fts WHERE paper_chunks_fts MATCH '\"obsolete_token_v1\"';",
        [],
        |row| row.get(0),
    )?;
    assert_eq!(orphan_hits, 0);
    Ok(())
}

#[test]
fn paper_chunks_fts_search_phrases_latex_symbols_fallback_and_doc_isolation()
-> Result<(), Box<dyn Error>> {
    let temp = TempDbGuard::new("paper_fts_search")?;
    let store = SqliteExperimentStore::open(&temp.db_path)?;
    let ws = sample_workspace("ws_paper_fts")?;
    store.ensure_workspace(&ws)?;

    let doc1 = PaperDocRecord {
        doc_id: "doc_primary".to_owned(),
        workspace_id: ws.workspace_id.clone(),
        source_kind: PaperSourceKind::LocalTex,
        source_ref: "papers/primary.tex".to_owned(),
        title: Some("Primary Paper".to_owned()),
        source_sha256: sha256_hex(b"primary"),
        chunk_count: 6,
        claim_count: 0,
        imported_at_ms: 1000,
    };
    let doc1_chunks = vec![
        PaperChunkRecord {
            chunk_id: "p1_decoy_hyphen".to_owned(),
            doc_id: "doc_primary".to_owned(),
            kind: PaperChunkKind::Section,
            ordinal: 0,
            label: None,
            title: "Stability Notes".to_owned(),
            content: "We enable gradient-clipping during warmup.".to_owned(),
            source_file: None,
            line_start: None,
        },
        PaperChunkRecord {
            chunk_id: "p1_exact_phrase".to_owned(),
            doc_id: "doc_primary".to_owned(),
            kind: PaperChunkKind::Section,
            ordinal: 1,
            label: None,
            title: "Training Recipe".to_owned(),
            content: "Adaptive gradient clipping stabilizes late epochs.".to_owned(),
            source_file: None,
            line_start: None,
        },
        PaperChunkRecord {
            chunk_id: "p1_latex_decoy".to_owned(),
            doc_id: "doc_primary".to_owned(),
            kind: PaperChunkKind::Section,
            ordinal: 2,
            label: None,
            title: "Notation".to_owned(),
            content: "Plain prose mentions mathcal L without macro syntax.".to_owned(),
            source_file: None,
            line_start: None,
        },
        PaperChunkRecord {
            chunk_id: "p1_latex_exact".to_owned(),
            doc_id: "doc_primary".to_owned(),
            kind: PaperChunkKind::Equation,
            ordinal: 3,
            label: Some("eq:obj".to_owned()),
            title: "Loss Objective".to_owned(),
            content: r"We minimize \mathcal{L} <= \tau across batches.".to_owned(),
            source_file: None,
            line_start: Some(55),
        },
        PaperChunkRecord {
            chunk_id: "p1_latex_fused".to_owned(),
            doc_id: "doc_primary".to_owned(),
            kind: PaperChunkKind::Equation,
            ordinal: 4,
            label: Some("eq:obj1".to_owned()),
            title: "Auxiliary Term".to_owned(),
            content: r"Auxiliary loss \mathcal{L}1 uses GradientClippingLayer.".to_owned(),
            source_file: None,
            line_start: Some(61),
        },
        PaperChunkRecord {
            chunk_id: "p1_unicode".to_owned(),
            doc_id: "doc_primary".to_owned(),
            kind: PaperChunkKind::Section,
            ordinal: 5,
            label: None,
            title: "注意力机制".to_owned(),
            content: "Benchmark Übung on sparse kernels.".to_owned(),
            source_file: None,
            line_start: None,
        },
    ];
    store.replace_paper_doc_and_contents(&doc1, &doc1_chunks, &[])?;

    let doc2 = PaperDocRecord {
        doc_id: "doc_other".to_owned(),
        workspace_id: ws.workspace_id.clone(),
        source_kind: PaperSourceKind::LocalTex,
        source_ref: "papers/other.tex".to_owned(),
        title: Some("Other Paper".to_owned()),
        source_sha256: sha256_hex(b"other"),
        chunk_count: 1,
        claim_count: 0,
        imported_at_ms: 1100,
    };
    let doc2_chunks = vec![PaperChunkRecord {
        chunk_id: "p2_isolated".to_owned(),
        doc_id: "doc_other".to_owned(),
        kind: PaperChunkKind::Equation,
        ordinal: 0,
        label: None,
        title: "Cross Doc".to_owned(),
        content: r"gradient clipping and \mathcal{L} <= 0 in doc_other".to_owned(),
        source_file: None,
        line_start: None,
    }];
    store.replace_paper_doc_and_contents(&doc2, &doc2_chunks, &[])?;

    assert!(
        store
            .search_paper_chunks_fts("doc_primary", "", 10)?
            .is_empty()
    );
    assert!(
        store
            .search_paper_chunks_fts("doc_primary", "   \t\n ", 10)?
            .is_empty()
    );
    assert!(
        store
            .search_paper_chunks_fts("doc_primary", "gradient", 0)?
            .is_empty()
    );

    let phrase_hits = store.search_paper_chunks_fts("doc_primary", "\"gradient clipping\"", 10)?;
    assert_eq!(
        phrase_hits
            .iter()
            .map(|c| c.chunk_id.as_str())
            .collect::<Vec<_>>(),
        vec!["p1_exact_phrase"]
    );

    let multi_term_hits =
        store.search_paper_chunks_fts("doc_primary", "Training stabilizes", 10)?;
    assert_eq!(
        multi_term_hits
            .iter()
            .map(|c| c.chunk_id.as_str())
            .collect::<Vec<_>>(),
        vec!["p1_exact_phrase"]
    );

    let latex_hits = store.search_paper_chunks_fts("doc_primary", r"\mathcal{L}", 10)?;
    assert_eq!(
        latex_hits
            .iter()
            .map(|c| c.chunk_id.as_str())
            .collect::<Vec<_>>(),
        vec!["p1_latex_exact", "p1_latex_fused"]
    );

    let camel_hits = store.search_paper_chunks_fts("doc_primary", "ClippingLayer", 10)?;
    assert_eq!(
        camel_hits
            .iter()
            .map(|c| c.chunk_id.as_str())
            .collect::<Vec<_>>(),
        vec!["p1_latex_fused"]
    );

    let punct_hits = store.search_paper_chunks_fts("doc_primary", "<=", 10)?;
    assert_eq!(
        punct_hits
            .iter()
            .map(|c| c.chunk_id.as_str())
            .collect::<Vec<_>>(),
        vec!["p1_latex_exact"]
    );

    let unicode_hits = store.search_paper_chunks_fts("doc_primary", "注意力 übung", 10)?;
    assert_eq!(
        unicode_hits
            .iter()
            .map(|c| c.chunk_id.as_str())
            .collect::<Vec<_>>(),
        vec!["p1_unicode"]
    );

    let other_hits = store.search_paper_chunks_fts("doc_other", r"\mathcal{L}", 10)?;
    assert_eq!(
        other_hits
            .iter()
            .map(|c| c.chunk_id.as_str())
            .collect::<Vec<_>>(),
        vec!["p2_isolated"]
    );
    drop(store);

    let raw = Connection::open(&temp.db_path)?;
    let mut stmt = raw.prepare(
        "EXPLAIN QUERY PLAN \
         SELECT pc.chunk_id \
         FROM paper_chunks_fts \
         INNER JOIN paper_chunks pc ON pc.row_id = paper_chunks_fts.rowid \
         WHERE paper_chunks_fts MATCH ?1 AND pc.doc_id = ?2 \
         ORDER BY bm25(paper_chunks_fts), pc.ordinal ASC, pc.chunk_id ASC;",
    )?;
    let mut rows = stmt.query(rusqlite::params!["\"gradient\"", "doc_primary"])?;
    let mut details = Vec::new();
    while let Some(row) = rows.next()? {
        let detail: String = row.get(3)?;
        details.push(detail);
    }
    let combined = details.join(" | ");
    assert!(
        combined.contains("paper_chunks_fts") && combined.contains("VIRTUAL TABLE INDEX"),
        "expected paper_chunks_fts virtual table index plan, got: {combined}"
    );
    Ok(())
}

#[test]
fn create_and_get_experiment_round_trips_slurm_and_container_targets() -> Result<(), Box<dyn Error>>
{
    let temp = TempDbGuard::new("slurm_container_targets")?;
    let store = SqliteExperimentStore::open(&temp.db_path)?;
    let ws = sample_workspace("ws_targets")?;
    store.ensure_workspace(&ws)?;

    let slurm_target = ExecTargetSpec::Slurm {
        profile: "h100_cluster".to_owned(),
        gpus: Some(4),
        time_limit_mins: Some(240),
    };
    let mut slurm_exp = sample_experiment("ws_targets", "exp_slurm_01", Some("k_slurm"), 1000)?;
    slurm_exp.target = slurm_target.clone();
    let created_slurm = store.create_experiment(&slurm_exp)?;
    assert_eq!(created_slurm.target, slurm_target);
    assert_eq!(
        store.get_experiment(&created_slurm.exp_id)?,
        Some(created_slurm.clone())
    );

    let docker_target = ExecTargetSpec::Container {
        runtime: ContainerRuntime::Docker,
        image: "nvcr.io/nvidia/pytorch:24.07-py3".to_owned(),
        mounts: vec!["data/train".to_owned(), "checkpoints".to_owned()],
        allow_network: true,
        cpus: Some(8),
    };
    let mut docker_exp =
        sample_experiment("ws_targets", "exp_container_docker", Some("k_docker"), 1100)?;
    docker_exp.target = docker_target.clone();
    let created_docker = store.create_experiment(&docker_exp)?;
    assert_eq!(created_docker.target, docker_target);
    assert_eq!(
        store.get_experiment(&created_docker.exp_id)?,
        Some(created_docker.clone())
    );

    let apptainer_target = ExecTargetSpec::Container {
        runtime: ContainerRuntime::Apptainer,
        image: "images/cuda12.sif".to_owned(),
        mounts: Vec::new(),
        allow_network: false,
        cpus: None,
    };
    let mut apptainer_exp = sample_experiment("ws_targets", "exp_container_apptainer", None, 1200)?;
    apptainer_exp.target = apptainer_target.clone();
    let created_apptainer = store.create_experiment(&apptainer_exp)?;
    assert_eq!(created_apptainer.target, apptainer_target);
    assert_eq!(
        store.get_experiment(&created_apptainer.exp_id)?,
        Some(created_apptainer)
    );

    let mut invalid_slurm = sample_experiment("ws_targets", "exp_bad_slurm", None, 1300)?;
    invalid_slurm.target = ExecTargetSpec::Slurm {
        profile: "h100".to_owned(),
        gpus: Some(0),
        time_limit_mins: None,
    };
    assert_eq!(
        store
            .create_experiment(&invalid_slurm)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    let mut invalid_container = sample_experiment("ws_targets", "exp_bad_container", None, 1400)?;
    invalid_container.target = ExecTargetSpec::Container {
        runtime: ContainerRuntime::Docker,
        image: "ubuntu:22.04".to_owned(),
        mounts: vec!["../escape".to_owned()],
        allow_network: false,
        cpus: Some(2),
    };
    assert_eq!(
        store
            .create_experiment(&invalid_container)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::PathTraversalDenied)
    );
    drop(store);

    let raw = Connection::open(&temp.db_path)?;
    let slurm_kind: String = raw.query_row(
        "SELECT target_kind FROM experiments WHERE exp_id = 'exp_slurm_01';",
        [],
        |row| row.get(0),
    )?;
    assert_eq!(slurm_kind, "slurm");
    let container_kind: String = raw.query_row(
        "SELECT target_kind FROM experiments WHERE exp_id = 'exp_container_docker';",
        [],
        |row| row.get(0),
    )?;
    assert_eq!(container_kind, "container");
    Ok(())
}
