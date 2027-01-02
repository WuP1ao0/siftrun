use rusqlite::{Connection, TransactionBehavior, params};
use siftrun_core::{Clock, CoreError, SQLITE_SCHEMA_VERSION, SystemClock};

use crate::error::{i64_to_u32, sqlite_err};

const INIT_PRAGMAS_SQL: &str = r#"
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;
PRAGMA temp_store = MEMORY;
PRAGMA wal_autocheckpoint = 256;
PRAGMA journal_size_limit = 1048576;
PRAGMA cache_size = -16000;
"#;

const DDL_V1: &str = r#"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at_ms INTEGER NOT NULL,
    checksum TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workspaces (
    workspace_id TEXT PRIMARY KEY,
    root_path TEXT NOT NULL,
    config_version INTEGER NOT NULL,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
    exp_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    idempotency_key TEXT,
    command_json TEXT NOT NULL,
    cwd_rel TEXT NOT NULL DEFAULT '.',
    env_json TEXT NOT NULL DEFAULT '{}',
    target_kind TEXT NOT NULL CHECK (target_kind IN ('local', 'ssh')),
    target_spec_json TEXT NOT NULL,
    timeout_secs INTEGER NOT NULL CHECK (timeout_secs > 0 AND timeout_secs <= 86400),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled', 'orphaned', 'timed_out')),
    exit_code INTEGER,
    os_pid INTEGER,
    attempt_number INTEGER NOT NULL DEFAULT 1,
    parent_exp_id TEXT REFERENCES experiments(exp_id) ON DELETE SET NULL,
    recovery_count INTEGER NOT NULL DEFAULT 0,
    created_at_ms INTEGER NOT NULL,
    started_at_ms INTEGER,
    finished_at_ms INTEGER,
    updated_at_ms INTEGER NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_experiments_idempotency
    ON experiments(workspace_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_experiments_workspace_status
    ON experiments(workspace_id, status, updated_at_ms DESC);

CREATE TABLE IF NOT EXISTS experiment_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_id TEXT NOT NULL REFERENCES experiments(exp_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL,
    UNIQUE(exp_id, seq)
);

CREATE TABLE IF NOT EXISTS log_chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_id TEXT NOT NULL REFERENCES experiments(exp_id) ON DELETE CASCADE,
    stream TEXT NOT NULL CHECK (stream IN ('stdout', 'stderr')),
    seq INTEGER NOT NULL,
    raw_bytes INTEGER NOT NULL CHECK (raw_bytes >= 0),
    compacted_bytes INTEGER NOT NULL CHECK (compacted_bytes >= 0),
    raw_line_count INTEGER NOT NULL CHECK (raw_line_count >= 0),
    compacted_line_count INTEGER NOT NULL CHECK (compacted_line_count >= 0),
    has_fatal_trace INTEGER NOT NULL DEFAULT 0 CHECK (has_fatal_trace IN (0, 1)),
    content_text TEXT NOT NULL,
    artifact_ref TEXT,
    created_at_ms INTEGER NOT NULL,
    UNIQUE(exp_id, stream, seq)
);

CREATE INDEX IF NOT EXISTS idx_log_chunks_exp_seq
    ON log_chunks(exp_id, seq);

CREATE VIRTUAL TABLE IF NOT EXISTS log_chunks_fts USING fts5(
    content_text,
    exp_id UNINDEXED,
    stream UNINDEXED,
    content='log_chunks',
    content_rowid='chunk_id',
    tokenize='unicode61 remove_diacritics 0'
);

CREATE TRIGGER IF NOT EXISTS log_chunks_ai AFTER INSERT ON log_chunks BEGIN
    INSERT INTO log_chunks_fts(rowid, content_text, exp_id, stream)
    VALUES (new.chunk_id, new.content_text, new.exp_id, new.stream);
END;

CREATE TRIGGER IF NOT EXISTS log_chunks_ad AFTER DELETE ON log_chunks BEGIN
    INSERT INTO log_chunks_fts(log_chunks_fts, rowid, content_text, exp_id, stream)
    VALUES ('delete', old.chunk_id, old.content_text, old.exp_id, old.stream);
END;

CREATE TRIGGER IF NOT EXISTS log_chunks_au AFTER UPDATE ON log_chunks BEGIN
    INSERT INTO log_chunks_fts(log_chunks_fts, rowid, content_text, exp_id, stream)
    VALUES ('delete', old.chunk_id, old.content_text, old.exp_id, old.stream);
    INSERT INTO log_chunks_fts(rowid, content_text, exp_id, stream)
    VALUES (new.chunk_id, new.content_text, new.exp_id, new.stream);
END;

CREATE TABLE IF NOT EXISTS metrics (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_id TEXT NOT NULL REFERENCES experiments(exp_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    step INTEGER,
    epoch INTEGER,
    value_f64 REAL,
    special_value TEXT CHECK (special_value IN ('nan', 'pos_inf', 'neg_inf')),
    unit TEXT,
    is_anomaly INTEGER NOT NULL DEFAULT 0 CHECK (is_anomaly IN (0, 1)),
    source_seq INTEGER NOT NULL,
    recorded_at_ms INTEGER NOT NULL,
    CHECK ((value_f64 IS NOT NULL AND special_value IS NULL) OR (value_f64 IS NULL AND special_value IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS idx_metrics_exp_name_step
    ON metrics(exp_id, name, step, metric_id);

CREATE TABLE IF NOT EXISTS audit_records (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_id TEXT NOT NULL REFERENCES experiments(exp_id) ON DELETE CASCADE,
    schema_version INTEGER NOT NULL,
    auditor_id TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('pass', 'warn', 'fail', 'unavailable')),
    findings_total INTEGER NOT NULL CHECK (findings_total >= 0),
    summary_json TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_records_exp_created
    ON audit_records(exp_id, created_at_ms DESC);
"#;

const DDL_V2: &str = r#"
CREATE TABLE IF NOT EXISTS run_artifacts (
    artifact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_id TEXT NOT NULL REFERENCES experiments(exp_id) ON DELETE CASCADE,
    path_rel TEXT NOT NULL,
    change_kind TEXT NOT NULL CHECK (change_kind IN ('created', 'modified', 'deleted', 'present')),
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    sha256 TEXT,
    mtime_ms INTEGER,
    is_text INTEGER NOT NULL DEFAULT 0 CHECK (is_text IN (0, 1)),
    text_excerpt TEXT,
    recorded_at_ms INTEGER NOT NULL,
    UNIQUE(exp_id, path_rel, change_kind)
);

CREATE INDEX IF NOT EXISTS idx_run_artifacts_exp_recorded
    ON run_artifacts(exp_id, recorded_at_ms DESC, artifact_id DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS run_artifacts_fts USING fts5(
    text_excerpt,
    path_rel UNINDEXED,
    exp_id UNINDEXED,
    content='run_artifacts',
    content_rowid='artifact_id',
    tokenize='unicode61 remove_diacritics 0'
);

CREATE TRIGGER IF NOT EXISTS run_artifacts_ai AFTER INSERT ON run_artifacts BEGIN
    INSERT INTO run_artifacts_fts(rowid, text_excerpt, path_rel, exp_id)
    VALUES (new.artifact_id, COALESCE(new.text_excerpt, ''), new.path_rel, new.exp_id);
END;

CREATE TRIGGER IF NOT EXISTS run_artifacts_ad AFTER DELETE ON run_artifacts BEGIN
    INSERT INTO run_artifacts_fts(run_artifacts_fts, rowid, text_excerpt, path_rel, exp_id)
    VALUES ('delete', old.artifact_id, COALESCE(old.text_excerpt, ''), old.path_rel, old.exp_id);
END;

CREATE TRIGGER IF NOT EXISTS run_artifacts_au AFTER UPDATE ON run_artifacts BEGIN
    INSERT INTO run_artifacts_fts(run_artifacts_fts, rowid, text_excerpt, path_rel, exp_id)
    VALUES ('delete', old.artifact_id, COALESCE(old.text_excerpt, ''), old.path_rel, old.exp_id);
    INSERT INTO run_artifacts_fts(rowid, text_excerpt, path_rel, exp_id)
    VALUES (new.artifact_id, COALESCE(new.text_excerpt, ''), new.path_rel, new.exp_id);
END;

CREATE TABLE IF NOT EXISTS repro_bookmarks (
    bookmark_id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
    exp_id TEXT REFERENCES experiments(exp_id) ON DELETE SET NULL,
    kind TEXT NOT NULL CHECK (kind IN ('best_run', 'pin', 'note', 'repro_brief', 'claim_binding')),
    bookmark_key TEXT NOT NULL,
    note TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    UNIQUE(workspace_id, kind, bookmark_key)
);

CREATE INDEX IF NOT EXISTS idx_repro_bookmarks_ws_updated
    ON repro_bookmarks(workspace_id, updated_at_ms DESC, bookmark_id DESC);
"#;

const DDL_V3: &str = r#"
ALTER TABLE experiments ADD COLUMN gpu_policy TEXT;
ALTER TABLE experiments ADD COLUMN guard_json TEXT;

CREATE TABLE run_lineage (
    exp_id TEXT PRIMARY KEY REFERENCES experiments(exp_id) ON DELETE CASCADE,
    git_head TEXT,
    git_dirty INTEGER NOT NULL DEFAULT 0 CHECK (git_dirty IN (0, 1)),
    dirty_diff_sha256 TEXT,
    diff_truncated INTEGER NOT NULL DEFAULT 0 CHECK (diff_truncated IN (0, 1)),
    command_fingerprint TEXT NOT NULL,
    env_fingerprint TEXT NOT NULL,
    hyperparams_json TEXT NOT NULL DEFAULT '{}',
    created_at_ms INTEGER NOT NULL
);

CREATE INDEX idx_experiments_workspace_queued_fifo
    ON experiments(workspace_id, created_at_ms ASC, exp_id ASC)
    WHERE status = 'queued';
"#;

const MIGRATION_STEPS: &[(u32, &str)] = &[(1, DDL_V1), (2, DDL_V2), (3, DDL_V3)];

pub(crate) fn initialize_connection(conn: &mut Connection) -> Result<(), CoreError> {
    conn.execute_batch(INIT_PRAGMAS_SQL)
        .map_err(|err| sqlite_err("apply initialization pragmas", err))?;

    verify_fts5_enabled(conn)?;
    verify_foreign_keys_enabled(conn)?;
    migrate_to_latest(conn)
}

pub(crate) fn read_user_version(conn: &Connection) -> Result<u32, CoreError> {
    let raw: i64 = conn
        .query_row("PRAGMA user_version;", [], |row| row.get(0))
        .map_err(|err| sqlite_err("read PRAGMA user_version", err))?;
    i64_to_u32("user_version", raw)
}

fn verify_fts5_enabled(conn: &Connection) -> Result<(), CoreError> {
    let enabled: i64 = conn
        .query_row(
            "SELECT sqlite_compileoption_used('ENABLE_FTS5');",
            [],
            |row| row.get(0),
        )
        .map_err(|err| sqlite_err("check ENABLE_FTS5 compile option", err))?;
    if enabled != 1 {
        return Err(CoreError::StorageFailure(
            "SQLite ENABLE_FTS5 compile option is required but disabled".to_owned(),
        ));
    }
    Ok(())
}

fn verify_foreign_keys_enabled(conn: &Connection) -> Result<(), CoreError> {
    let enabled: i64 = conn
        .query_row("PRAGMA foreign_keys;", [], |row| row.get(0))
        .map_err(|err| sqlite_err("check PRAGMA foreign_keys", err))?;
    if enabled != 1 {
        return Err(CoreError::StorageFailure(
            "SQLite foreign_keys pragma failed to enable".to_owned(),
        ));
    }
    Ok(())
}

fn migrate_to_latest(conn: &mut Connection) -> Result<(), CoreError> {
    let current = read_user_version(conn)?;
    if current > SQLITE_SCHEMA_VERSION {
        return Err(CoreError::StorageFailure(format!(
            "database schema version {current} exceeds supported version {SQLITE_SCHEMA_VERSION}"
        )));
    }
    if current == SQLITE_SCHEMA_VERSION {
        return Ok(());
    }

    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|err| sqlite_err("begin migration transaction", err))?;

    let mut version = read_user_version(&tx)?;
    if version > SQLITE_SCHEMA_VERSION {
        return Err(CoreError::StorageFailure(format!(
            "database schema version {version} exceeds supported version {SQLITE_SCHEMA_VERSION}"
        )));
    }

    for &(step_version, ddl) in MIGRATION_STEPS {
        if step_version <= version || step_version > SQLITE_SCHEMA_VERSION {
            continue;
        }
        tx.execute_batch(ddl)
            .map_err(|err| sqlite_err(step_context(step_version), err))?;
        record_migration(&tx, step_version, ddl)?;
        set_user_version(&tx, step_version)?;
        version = step_version;
    }

    if version != SQLITE_SCHEMA_VERSION {
        return Err(CoreError::StorageFailure(format!(
            "database schema migration stopped at version {version}, expected {SQLITE_SCHEMA_VERSION}"
        )));
    }

    tx.commit()
        .map_err(|err| sqlite_err("commit migration transaction", err))?;
    Ok(())
}

fn step_context(version: u32) -> &'static str {
    match version {
        1 => "apply v1 schema DDL",
        2 => "apply v2 schema DDL",
        3 => "apply v3 schema DDL",
        _ => "apply schema DDL",
    }
}

fn record_migration(
    tx: &rusqlite::Transaction<'_>,
    version: u32,
    ddl: &str,
) -> Result<(), CoreError> {
    let now_ms = SystemClock.now_epoch_ms();
    let checksum = fnv1a_hex(ddl.as_bytes());
    tx.execute(
        "INSERT OR IGNORE INTO schema_migrations (version, applied_at_ms, checksum) VALUES (?1, ?2, ?3);",
        params![i64::from(version), now_ms, checksum],
    )
    .map_err(|err| sqlite_err("record schema migration", err))?;
    Ok(())
}

fn set_user_version(tx: &rusqlite::Transaction<'_>, version: u32) -> Result<(), CoreError> {
    let set_version_sql = format!("PRAGMA user_version = {version};");
    tx.execute_batch(&set_version_sql)
        .map_err(|err| sqlite_err("set PRAGMA user_version", err))?;
    Ok(())
}

fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("fnv1a64:{hash:016x}")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use rusqlite::{Connection, params};
    use siftrun_core::{
        ArtifactChangeKind, ArtifactEntry, ErrorCode, ExecTargetSpec, ExperimentId,
        ExperimentStore, MetricQuery, ReproBookmark, ReproBookmarkKind, RunLineage,
        SQLITE_SCHEMA_VERSION, WorkspaceId, sha256_hex,
    };

    use super::{DDL_V1, DDL_V2, fnv1a_hex};
    use crate::store::SqliteExperimentStore;

    struct TempDb {
        dir: PathBuf,
        path: PathBuf,
    }

    impl TempDb {
        fn new(label: &str) -> Result<Self, Box<dyn Error>> {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let pid = std::process::id();
            let dir = std::env::temp_dir().join(format!("siftrun_migration_{label}_{pid}_{nanos}"));
            std::fs::create_dir_all(&dir)?;
            let path = dir.join("state.sqlite3");
            Ok(Self { dir, path })
        }
    }

    impl Drop for TempDb {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn genuine_v1_database_migrates_to_v3_and_keeps_rows_and_fts_integrity()
    -> Result<(), Box<dyn Error>> {
        let temp = TempDb::new("v1_fixture")?;
        {
            let raw = Connection::open(&temp.path)?;
            raw.execute_batch("PRAGMA foreign_keys = ON;")?;
            raw.execute_batch(DDL_V1)?;
            raw.execute(
                "INSERT INTO schema_migrations (version, applied_at_ms, checksum) VALUES (1, 1000, ?1);",
                params![fnv1a_hex(DDL_V1.as_bytes())],
            )?;
            raw.execute_batch("PRAGMA user_version = 1;")?;
            raw.execute(
                "INSERT INTO workspaces (workspace_id, root_path, config_version, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5);",
                params!["ws_v1", "/workspace/v1", 1i64, 1000i64, 1100i64],
            )?;
            let target_json = serde_json::to_string(&ExecTargetSpec::Local)?;
            raw.execute(
                "INSERT INTO experiments (exp_id, workspace_id, name, command_json, cwd_rel, env_json, target_kind, target_spec_json, timeout_secs, status, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12);",
                params![
                    "exp_v1",
                    "ws_v1",
                    "train-v1",
                    "[\"python\"]",
                    "runs/exp",
                    "{}",
                    "local",
                    target_json,
                    600i64,
                    "succeeded",
                    2000i64,
                    3000i64,
                ],
            )?;
            raw.execute(
                "INSERT INTO experiments (exp_id, workspace_id, name, command_json, cwd_rel, env_json, target_kind, target_spec_json, timeout_secs, status, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12);",
                params![
                    "exp_v1_q_late",
                    "ws_v1",
                    "queued-late",
                    "[\"python\"]",
                    "runs/q2",
                    "{}",
                    "local",
                    target_json,
                    600i64,
                    "queued",
                    2500i64,
                    2500i64,
                ],
            )?;
            raw.execute(
                "INSERT INTO experiments (exp_id, workspace_id, name, command_json, cwd_rel, env_json, target_kind, target_spec_json, timeout_secs, status, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12);",
                params![
                    "exp_v1_q_early",
                    "ws_v1",
                    "queued-early",
                    "[\"python\"]",
                    "runs/q1",
                    "{}",
                    "local",
                    target_json,
                    600i64,
                    "queued",
                    2400i64,
                    2400i64,
                ],
            )?;
            raw.execute(
                "INSERT INTO log_chunks (exp_id, stream, seq, raw_bytes, compacted_bytes, raw_line_count, compacted_line_count, has_fatal_trace, content_text, created_at_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10);",
                params![
                    "exp_v1",
                    "stdout",
                    1i64,
                    64i64,
                    32i64,
                    2i64,
                    1i64,
                    0i64,
                    "v1 legacy log line converged",
                    2100i64,
                ],
            )?;
            raw.execute(
                "INSERT INTO metrics (exp_id, name, step, epoch, value_f64, special_value, unit, is_anomaly, source_seq, recorded_at_ms) VALUES (?1, ?2, ?3, ?4, ?5, NULL, ?6, ?7, ?8, ?9);",
                params!["exp_v1", "loss", 10i64, 1i64, 0.42f64, "unit", 0i64, 1i64, 2100i64],
            )?;
        }

        let store = SqliteExperimentStore::open(&temp.path)?;
        assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
        assert_eq!(SQLITE_SCHEMA_VERSION, 3);
        let exp_id = ExperimentId::new("exp_v1")?;
        let workspace_id = WorkspaceId::new("ws_v1")?;
        let experiment = store
            .get_experiment(&exp_id)?
            .ok_or("expected v1 experiment row preserved")?;
        assert_eq!(experiment.name, "train-v1");
        let logs = store.list_log_chunks(&exp_id, None, None, 10, false)?;
        assert_eq!(logs.len(), 1);
        assert!(logs[0].content_text.contains("legacy log line"));
        let metrics = store.query_metrics(&MetricQuery {
            exp_id: exp_id.clone(),
            names: None,
            limit: 10,
        })?;
        assert_eq!(metrics.len(), 1);
        assert_eq!(metrics[0].name, "loss");

        let entries = vec![
            ArtifactEntry {
                path_rel: "runs/exp_01/out.txt".to_owned(),
                change_kind: ArtifactChangeKind::Created,
                size_bytes: 128,
                sha256: None,
                mtime_ms: Some(3000),
                is_text: true,
                text_excerpt: Some("checkpoint converged marker".to_owned()),
            },
            ArtifactEntry {
                path_rel: "runs/exp_01/weights.bin".to_owned(),
                change_kind: ArtifactChangeKind::Created,
                size_bytes: 4096,
                sha256: None,
                mtime_ms: Some(3001),
                is_text: false,
                text_excerpt: Some("must be cleared".to_owned()),
            },
        ];
        store.record_run_artifacts(&exp_id, &entries, 4000)?;
        let listed = store.list_run_artifacts(&exp_id, 10)?;
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[1].text_excerpt, None);
        let hits = store.search_run_artifacts_fts(&workspace_id, "converged", 10)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path_rel, "runs/exp_01/out.txt");

        let bookmark = ReproBookmark {
            workspace_id: workspace_id.clone(),
            exp_id: Some(exp_id.clone()),
            kind: ReproBookmarkKind::BestRun,
            bookmark_key: "best_v1".to_owned(),
            note: Some("promoted from v1".to_owned()),
            payload_json: "{\"step\":10}".to_owned(),
            created_at_ms: 4100,
            updated_at_ms: 4200,
        };
        let bookmark_id = store.upsert_repro_bookmark(&bookmark)?;
        assert!(bookmark_id > 0);
        let bookmarks = store.list_repro_bookmarks(&workspace_id, 10)?;
        assert_eq!(bookmarks, vec![bookmark]);

        let mut hyperparams = BTreeMap::new();
        hyperparams.insert("lr".to_owned(), "1e-3".to_owned());
        let lineage = RunLineage {
            exp_id: exp_id.clone(),
            git_head: Some("2c44daa9927bc09cec68ef47fea6100911e58a65".to_owned()),
            git_dirty: true,
            dirty_diff_sha256: Some(sha256_hex(b"v1-to-v3-diff")),
            diff_truncated: false,
            command_fingerprint: sha256_hex(b"cmd-v1"),
            env_fingerprint: sha256_hex(b"env-v1"),
            hyperparams,
            created_at_ms: 4300,
        };
        store.record_run_lineage(&lineage)?;
        assert_eq!(store.get_run_lineage(&exp_id)?, Some(lineage));

        let queued = store.list_queued_experiments(&workspace_id, 10)?;
        assert_eq!(
            queued
                .iter()
                .map(|row| row.exp_id.as_str())
                .collect::<Vec<_>>(),
            vec!["exp_v1_q_early", "exp_v1_q_late"]
        );
        drop(store);

        let raw = Connection::open(&temp.path)?;
        raw.execute_batch("PRAGMA foreign_keys = ON;")?;
        let user_version: i64 = raw.query_row("PRAGMA user_version;", [], |row| row.get(0))?;
        assert_eq!(user_version, 3);
        let versions: Vec<i64> = {
            let mut stmt =
                raw.prepare("SELECT version FROM schema_migrations ORDER BY version ASC;")?;
            let rows = stmt.query_map([], |row| row.get(0))?;
            let mut collected = Vec::new();
            for row in rows {
                collected.push(row?);
            }
            collected
        };
        assert_eq!(versions, vec![1, 2, 3]);
        let (gpu_policy, guard_json): (Option<String>, Option<String>) = raw.query_row(
            "SELECT gpu_policy, guard_json FROM experiments WHERE exp_id = 'exp_v1';",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        assert_eq!(gpu_policy, None);
        assert_eq!(guard_json, None);
        let queued_idx_count: i64 = raw.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_experiments_workspace_queued_fifo';",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(queued_idx_count, 1);
        let integrity: String = raw.query_row("PRAGMA integrity_check;", [], |row| row.get(0))?;
        assert_eq!(integrity, "ok");
        let fk_violations: i64 = raw.query_row(
            "SELECT COUNT(*) FROM pragma_foreign_key_check;",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(fk_violations, 0);
        raw.execute_batch(
            "INSERT INTO run_artifacts_fts(run_artifacts_fts) VALUES('integrity-check');",
        )?;
        raw.execute_batch("INSERT INTO log_chunks_fts(log_chunks_fts) VALUES('integrity-check');")?;
        raw.execute(
            "UPDATE run_artifacts SET text_excerpt = 'rotated keyword marker' WHERE path_rel = 'runs/exp_01/out.txt';",
            [],
        )?;
        raw.execute_batch(
            "INSERT INTO run_artifacts_fts(run_artifacts_fts) VALUES('integrity-check');",
        )?;
        raw.execute(
            "UPDATE run_artifacts SET text_excerpt = 'binary now text marker' WHERE path_rel = 'runs/exp_01/weights.bin';",
            [],
        )?;
        raw.execute_batch(
            "INSERT INTO run_artifacts_fts(run_artifacts_fts) VALUES('integrity-check');",
        )?;
        raw.execute(
            "DELETE FROM run_artifacts WHERE path_rel = 'runs/exp_01/weights.bin';",
            [],
        )?;
        raw.execute_batch(
            "INSERT INTO run_artifacts_fts(run_artifacts_fts) VALUES('integrity-check');",
        )?;
        raw.execute("DELETE FROM run_artifacts;", [])?;
        raw.execute_batch(
            "INSERT INTO run_artifacts_fts(run_artifacts_fts) VALUES('integrity-check');",
        )?;
        let fts_hits: i64 = raw.query_row(
            "SELECT COUNT(*) FROM run_artifacts_fts WHERE run_artifacts_fts MATCH '\"rotated\"';",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(fts_hits, 0);
        Ok(())
    }

    #[test]
    fn genuine_v2_database_migrates_to_v3_and_keeps_rows_and_fts_integrity()
    -> Result<(), Box<dyn Error>> {
        let temp = TempDb::new("v2_fixture")?;
        {
            let raw = Connection::open(&temp.path)?;
            raw.execute_batch("PRAGMA foreign_keys = ON;")?;
            raw.execute_batch(DDL_V1)?;
            raw.execute(
                "INSERT INTO schema_migrations (version, applied_at_ms, checksum) VALUES (1, 1000, ?1);",
                params![fnv1a_hex(DDL_V1.as_bytes())],
            )?;
            raw.execute_batch(DDL_V2)?;
            raw.execute(
                "INSERT INTO schema_migrations (version, applied_at_ms, checksum) VALUES (2, 1500, ?1);",
                params![fnv1a_hex(DDL_V2.as_bytes())],
            )?;
            raw.execute_batch("PRAGMA user_version = 2;")?;
            raw.execute(
                "INSERT INTO workspaces (workspace_id, root_path, config_version, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5);",
                params!["ws_v2", "/workspace/v2", 1i64, 1000i64, 1500i64],
            )?;
            let target_json = serde_json::to_string(&ExecTargetSpec::Local)?;
            raw.execute(
                "INSERT INTO experiments (exp_id, workspace_id, name, command_json, cwd_rel, env_json, target_kind, target_spec_json, timeout_secs, status, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12);",
                params![
                    "exp_v2_done",
                    "ws_v2",
                    "train-v2-done",
                    "[\"python\"]",
                    "runs/done",
                    "{}",
                    "local",
                    target_json,
                    600i64,
                    "succeeded",
                    2000i64,
                    3000i64,
                ],
            )?;
            raw.execute(
                "INSERT INTO experiments (exp_id, workspace_id, name, command_json, cwd_rel, env_json, target_kind, target_spec_json, timeout_secs, status, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12);",
                params![
                    "exp_v2_qb",
                    "ws_v2",
                    "queued-b",
                    "[\"python\"]",
                    "runs/qb",
                    "{}",
                    "local",
                    target_json,
                    600i64,
                    "queued",
                    2100i64,
                    2100i64,
                ],
            )?;
            raw.execute(
                "INSERT INTO experiments (exp_id, workspace_id, name, command_json, cwd_rel, env_json, target_kind, target_spec_json, timeout_secs, status, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12);",
                params![
                    "exp_v2_qa",
                    "ws_v2",
                    "queued-a",
                    "[\"python\"]",
                    "runs/qa",
                    "{}",
                    "local",
                    target_json,
                    600i64,
                    "queued",
                    2100i64,
                    2100i64,
                ],
            )?;
            raw.execute(
                "INSERT INTO run_artifacts (exp_id, path_rel, change_kind, size_bytes, sha256, mtime_ms, is_text, text_excerpt, recorded_at_ms) VALUES (?1, ?2, ?3, ?4, NULL, ?5, 1, ?6, ?7);",
                params![
                    "exp_v2_done",
                    "runs/done/report.txt",
                    "created",
                    256i64,
                    2900i64,
                    "v2 artifact search sentinel converged",
                    2950i64,
                ],
            )?;
            raw.execute(
                "INSERT INTO repro_bookmarks (workspace_id, exp_id, kind, bookmark_key, note, payload_json, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8);",
                params![
                    "ws_v2",
                    "exp_v2_done",
                    "best_run",
                    "v2_best",
                    "carried from v2",
                    "{\"loss\":0.19}",
                    2960i64,
                    2970i64,
                ],
            )?;
        }

        let store = SqliteExperimentStore::open(&temp.path)?;
        assert_eq!(store.schema_version()?, 3);
        let ws_id = WorkspaceId::new("ws_v2")?;
        let done_id = ExperimentId::new("exp_v2_done")?;

        let artifacts = store.list_run_artifacts(&done_id, 10)?;
        assert_eq!(artifacts.len(), 1);
        assert_eq!(artifacts[0].path_rel, "runs/done/report.txt");
        let fts_hits = store.search_run_artifacts_fts(&ws_id, "sentinel", 10)?;
        assert_eq!(fts_hits.len(), 1);
        assert_eq!(fts_hits[0].path_rel, "runs/done/report.txt");
        let bookmarks = store.list_repro_bookmarks(&ws_id, 10)?;
        assert_eq!(bookmarks.len(), 1);
        assert_eq!(bookmarks[0].bookmark_key, "v2_best");

        let queued = store.list_queued_experiments(&ws_id, 10)?;
        assert_eq!(
            queued
                .iter()
                .map(|row| row.exp_id.as_str())
                .collect::<Vec<_>>(),
            vec!["exp_v2_qa", "exp_v2_qb"]
        );

        let mut hyperparams = BTreeMap::new();
        hyperparams.insert("batch_size".to_owned(), "32".to_owned());
        let lineage = RunLineage {
            exp_id: done_id.clone(),
            git_head: Some("2c44daa9927bc09cec68ef47fea6100911e58a65".to_owned()),
            git_dirty: false,
            dirty_diff_sha256: None,
            diff_truncated: false,
            command_fingerprint: sha256_hex(b"v2-cmd"),
            env_fingerprint: sha256_hex(b"v2-env"),
            hyperparams,
            created_at_ms: 4000,
        };
        store.record_run_lineage(&lineage)?;
        assert_eq!(store.get_run_lineage(&done_id)?, Some(lineage));
        drop(store);

        let raw = Connection::open(&temp.path)?;
        raw.execute_batch("PRAGMA foreign_keys = ON;")?;
        let user_version: i64 = raw.query_row("PRAGMA user_version;", [], |row| row.get(0))?;
        assert_eq!(user_version, 3);
        let versions: Vec<i64> = {
            let mut stmt =
                raw.prepare("SELECT version FROM schema_migrations ORDER BY version ASC;")?;
            let rows = stmt.query_map([], |row| row.get(0))?;
            let mut collected = Vec::new();
            for row in rows {
                collected.push(row?);
            }
            collected
        };
        assert_eq!(versions, vec![1, 2, 3]);
        let (gpu_policy, guard_json): (Option<String>, Option<String>) = raw.query_row(
            "SELECT gpu_policy, guard_json FROM experiments WHERE exp_id = 'exp_v2_done';",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        assert_eq!(gpu_policy, None);
        assert_eq!(guard_json, None);
        let integrity: String = raw.query_row("PRAGMA integrity_check;", [], |row| row.get(0))?;
        assert_eq!(integrity, "ok");
        let fk_violations: i64 = raw.query_row(
            "SELECT COUNT(*) FROM pragma_foreign_key_check;",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(fk_violations, 0);
        raw.execute_batch(
            "INSERT INTO run_artifacts_fts(run_artifacts_fts) VALUES('integrity-check');",
        )?;
        raw.execute_batch("INSERT INTO log_chunks_fts(log_chunks_fts) VALUES('integrity-check');")?;
        Ok(())
    }

    #[test]
    fn reopen_of_v3_database_is_idempotent_and_future_version_fails_closed()
    -> Result<(), Box<dyn Error>> {
        let temp = TempDb::new("reopen_v3")?;
        let first = SqliteExperimentStore::open(&temp.path)?;
        assert_eq!(first.schema_version()?, 3);
        drop(first);
        {
            let raw = Connection::open(&temp.path)?;
            raw.execute(
                "UPDATE schema_migrations SET applied_at_ms = 777 WHERE version = 3;",
                [],
            )?;
        }
        let second = SqliteExperimentStore::open(&temp.path)?;
        assert_eq!(second.schema_version()?, 3);
        drop(second);
        {
            let raw = Connection::open(&temp.path)?;
            let count: i64 =
                raw.query_row("SELECT COUNT(*) FROM schema_migrations;", [], |row| {
                    row.get(0)
                })?;
            assert_eq!(count, 3);
            let applied: i64 = raw.query_row(
                "SELECT applied_at_ms FROM schema_migrations WHERE version = 3;",
                [],
                |row| row.get(0),
            )?;
            assert_eq!(applied, 777);
            raw.execute_batch("PRAGMA user_version = 4;")?;
        }
        let err = SqliteExperimentStore::open(&temp.path)
            .err()
            .ok_or("expected future version to fail closed")?;
        assert_eq!(err.code(), ErrorCode::StorageFailure);
        assert!(err.to_string().contains("exceeds supported version"));
        Ok(())
    }
}
