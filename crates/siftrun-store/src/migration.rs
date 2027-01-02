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

const DDL_V4: &str = r#"
CREATE TABLE experiments_v4 (
    exp_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    idempotency_key TEXT,
    command_json TEXT NOT NULL,
    cwd_rel TEXT NOT NULL DEFAULT '.',
    env_json TEXT NOT NULL DEFAULT '{}',
    target_kind TEXT NOT NULL CHECK (target_kind IN ('local', 'ssh', 'slurm', 'container')),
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
    updated_at_ms INTEGER NOT NULL,
    gpu_policy TEXT,
    guard_json TEXT
);

INSERT INTO experiments_v4 (
    exp_id, workspace_id, name, idempotency_key, command_json, cwd_rel, env_json,
    target_kind, target_spec_json, timeout_secs, status, exit_code, os_pid,
    attempt_number, parent_exp_id, recovery_count, created_at_ms, started_at_ms,
    finished_at_ms, updated_at_ms, gpu_policy, guard_json
)
SELECT
    exp_id, workspace_id, name, idempotency_key, command_json, cwd_rel, env_json,
    target_kind, target_spec_json, timeout_secs, status, exit_code, os_pid,
    attempt_number, parent_exp_id, recovery_count, created_at_ms, started_at_ms,
    finished_at_ms, updated_at_ms, gpu_policy, guard_json
FROM experiments;

DROP TABLE experiments;
ALTER TABLE experiments_v4 RENAME TO experiments;

CREATE UNIQUE INDEX IF NOT EXISTS idx_experiments_idempotency
    ON experiments(workspace_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_experiments_workspace_status
    ON experiments(workspace_id, status, updated_at_ms DESC);

CREATE INDEX IF NOT EXISTS idx_experiments_workspace_queued_fifo
    ON experiments(workspace_id, created_at_ms ASC, exp_id ASC)
    WHERE status = 'queued';

CREATE TABLE IF NOT EXISTS asset_cache (
    asset_id TEXT PRIMARY KEY,
    source_url TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    cache_path TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL,
    last_used_at_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_asset_cache_sha256
    ON asset_cache(sha256);

CREATE INDEX IF NOT EXISTS idx_asset_cache_last_used
    ON asset_cache(last_used_at_ms DESC, asset_id ASC);

CREATE TABLE IF NOT EXISTS paper_docs (
    doc_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
    source_kind TEXT NOT NULL CHECK (source_kind IN ('local_tex', 'local_tar_gz', 'arxiv')),
    source_ref TEXT NOT NULL,
    title TEXT,
    source_sha256 TEXT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
    claim_count INTEGER NOT NULL DEFAULT 0 CHECK (claim_count >= 0),
    imported_at_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_paper_docs_workspace
    ON paper_docs(workspace_id, imported_at_ms DESC, doc_id ASC);

CREATE TABLE IF NOT EXISTS paper_chunks (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id TEXT NOT NULL UNIQUE,
    doc_id TEXT NOT NULL REFERENCES paper_docs(doc_id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('section', 'equation', 'table')),
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    label TEXT,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    source_file TEXT,
    line_start INTEGER
);

CREATE INDEX IF NOT EXISTS idx_paper_chunks_doc_kind_ordinal
    ON paper_chunks(doc_id, kind, ordinal ASC, chunk_id ASC);

CREATE VIRTUAL TABLE IF NOT EXISTS paper_chunks_fts USING fts5(
    title,
    content,
    doc_id UNINDEXED,
    chunk_id UNINDEXED,
    kind UNINDEXED,
    content='paper_chunks',
    content_rowid='row_id',
    tokenize='unicode61 remove_diacritics 0'
);

CREATE TRIGGER IF NOT EXISTS paper_chunks_ai AFTER INSERT ON paper_chunks BEGIN
    INSERT INTO paper_chunks_fts(rowid, title, content, doc_id, chunk_id, kind)
    VALUES (new.row_id, COALESCE(new.title, ''), COALESCE(new.content, ''), new.doc_id, new.chunk_id, new.kind);
END;

CREATE TRIGGER IF NOT EXISTS paper_chunks_ad AFTER DELETE ON paper_chunks BEGIN
    INSERT INTO paper_chunks_fts(paper_chunks_fts, rowid, title, content, doc_id, chunk_id, kind)
    VALUES ('delete', old.row_id, COALESCE(old.title, ''), COALESCE(old.content, ''), old.doc_id, old.chunk_id, old.kind);
END;

CREATE TRIGGER IF NOT EXISTS paper_chunks_au AFTER UPDATE ON paper_chunks BEGIN
    INSERT INTO paper_chunks_fts(paper_chunks_fts, rowid, title, content, doc_id, chunk_id, kind)
    VALUES ('delete', old.row_id, COALESCE(old.title, ''), COALESCE(old.content, ''), old.doc_id, old.chunk_id, old.kind);
    INSERT INTO paper_chunks_fts(rowid, title, content, doc_id, chunk_id, kind)
    VALUES (new.row_id, COALESCE(new.title, ''), COALESCE(new.content, ''), new.doc_id, new.chunk_id, new.kind);
END;

CREATE TABLE IF NOT EXISTS paper_claims (
    claim_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES paper_docs(doc_id) ON DELETE CASCADE,
    table_id TEXT NOT NULL,
    method_label TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    goal TEXT NOT NULL CHECK (goal IN ('min', 'max')),
    expected_value REAL NOT NULL,
    tolerance REAL,
    unit TEXT,
    dataset TEXT,
    status TEXT NOT NULL DEFAULT 'unverified' CHECK (status IN ('unverified', 'verified', 'failed')),
    UNIQUE(doc_id, table_id, method_label, metric_name)
);

CREATE INDEX IF NOT EXISTS idx_paper_claims_doc_status
    ON paper_claims(doc_id, status);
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

    if current < 3 {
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

        tx.commit()
            .map_err(|err| sqlite_err("commit migration transaction", err))?;
    }

    let post_v3 = read_user_version(conn)?;
    if post_v3 > SQLITE_SCHEMA_VERSION {
        return Err(CoreError::StorageFailure(format!(
            "database schema version {post_v3} exceeds supported version {SQLITE_SCHEMA_VERSION}"
        )));
    }
    if post_v3 == 3 {
        migrate_v3_to_v4(conn)?;
    }

    let final_version = read_user_version(conn)?;
    if final_version != SQLITE_SCHEMA_VERSION {
        return Err(CoreError::StorageFailure(format!(
            "database schema migration stopped at version {final_version}, expected {SQLITE_SCHEMA_VERSION}"
        )));
    }
    verify_foreign_keys_enabled(conn)?;
    Ok(())
}

fn migrate_v3_to_v4(conn: &mut Connection) -> Result<(), CoreError> {
    conn.execute_batch("PRAGMA foreign_keys = OFF;")
        .map_err(|err| sqlite_err("disable foreign_keys for v4 migration", err))?;

    let tx_result = apply_v3_to_v4_transaction(conn);

    let fk_check_result = if tx_result.is_ok() {
        check_foreign_key_violations(conn)
    } else {
        Ok(Vec::new())
    };

    let reenable_result = conn
        .execute_batch("PRAGMA foreign_keys = ON;")
        .map_err(|err| sqlite_err("re-enable foreign_keys after v4 migration", err))
        .and_then(|()| verify_foreign_keys_enabled(conn));

    tx_result?;
    reenable_result?;

    let violations = fk_check_result?;
    if !violations.is_empty() {
        return Err(CoreError::StorageFailure(format!(
            "v4 migration failed foreign_key_check with {} violation(s): {}",
            violations.len(),
            violations.join("; ")
        )));
    }
    Ok(())
}

fn apply_v3_to_v4_transaction(conn: &mut Connection) -> Result<(), CoreError> {
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|err| sqlite_err("begin v4 migration transaction", err))?;

    let version = read_user_version(&tx)?;
    if version > SQLITE_SCHEMA_VERSION {
        return Err(CoreError::StorageFailure(format!(
            "database schema version {version} exceeds supported version {SQLITE_SCHEMA_VERSION}"
        )));
    }
    if version >= 4 {
        tx.commit()
            .map_err(|err| sqlite_err("commit no-op v4 migration transaction", err))?;
        return Ok(());
    }
    if version != 3 {
        return Err(CoreError::StorageFailure(format!(
            "v4 migration requires schema version 3, found {version}"
        )));
    }

    tx.execute_batch(DDL_V4)
        .map_err(|err| sqlite_err(step_context(4), err))?;
    record_migration(&tx, 4, DDL_V4)?;
    set_user_version(&tx, 4)?;

    let tx_violations = check_foreign_key_violations(&tx)?;
    if !tx_violations.is_empty() {
        return Err(CoreError::StorageFailure(format!(
            "v4 migration failed foreign_key_check before commit with {} violation(s): {}",
            tx_violations.len(),
            tx_violations.join("; ")
        )));
    }

    tx.commit()
        .map_err(|err| sqlite_err("commit v4 migration transaction", err))?;
    Ok(())
}

fn check_foreign_key_violations(conn: &Connection) -> Result<Vec<String>, CoreError> {
    let mut stmt = conn
        .prepare("PRAGMA foreign_key_check;")
        .map_err(|err| sqlite_err("prepare PRAGMA foreign_key_check", err))?;
    let mut rows = stmt
        .query([])
        .map_err(|err| sqlite_err("query PRAGMA foreign_key_check", err))?;
    let mut violations = Vec::new();
    while let Some(row) = rows
        .next()
        .map_err(|err| sqlite_err("iterate PRAGMA foreign_key_check", err))?
    {
        let table: String = row
            .get(0)
            .map_err(|err| sqlite_err("read foreign_key_check table", err))?;
        let rowid: Option<i64> = row
            .get(1)
            .map_err(|err| sqlite_err("read foreign_key_check rowid", err))?;
        let parent: String = row
            .get(2)
            .map_err(|err| sqlite_err("read foreign_key_check parent", err))?;
        let fkid: i64 = row
            .get(3)
            .map_err(|err| sqlite_err("read foreign_key_check fkid", err))?;
        violations.push(format!(
            "table={table} rowid={rowid:?} parent={parent} fkid={fkid}"
        ));
    }
    Ok(violations)
}

fn step_context(version: u32) -> &'static str {
    match version {
        1 => "apply v1 schema DDL",
        2 => "apply v2 schema DDL",
        3 => "apply v3 schema DDL",
        4 => "apply v4 schema DDL",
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
        AUDIT_SUMMARY_SCHEMA_VERSION, ArtifactChangeKind, ArtifactEntry, AssetCacheRecord,
        AuditSummary, AuditVerdict, ContainerRuntime, EarlyStopGuard, ErrorCode, ExecTargetSpec,
        ExperimentId, ExperimentStore, GpuPolicy, GuardGoal, MetricQuery, NewExperiment,
        PaperChunkKind, PaperChunkRecord, PaperClaimRecord, PaperClaimStatus, PaperDocRecord,
        PaperSourceKind, ReproBookmark, ReproBookmarkKind, RunLineage, SQLITE_SCHEMA_VERSION,
        WorkspaceId, sha256_hex,
    };

    use super::{DDL_V1, DDL_V2, DDL_V3, DDL_V4, fnv1a_hex, initialize_connection};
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
    fn genuine_v1_database_migrates_to_v4_and_keeps_rows_and_fts_integrity()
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
        assert_eq!(SQLITE_SCHEMA_VERSION, 4);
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
        assert_eq!(user_version, 4);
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
        assert_eq!(versions, vec![1, 2, 3, 4]);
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
        raw.execute_batch(
            "INSERT INTO paper_chunks_fts(paper_chunks_fts) VALUES('integrity-check');",
        )?;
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
    fn genuine_v2_database_migrates_to_v4_and_keeps_rows_and_fts_integrity()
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
        assert_eq!(store.schema_version()?, 4);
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
        assert_eq!(user_version, 4);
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
        assert_eq!(versions, vec![1, 2, 3, 4]);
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
        raw.execute_batch(
            "INSERT INTO paper_chunks_fts(paper_chunks_fts) VALUES('integrity-check');",
        )?;
        Ok(())
    }

    #[test]
    fn genuine_v3_database_migrates_to_v4_losslessly_with_fk_and_index_checks()
    -> Result<(), Box<dyn Error>> {
        let temp = TempDb::new("v3_fixture")?;
        let policy = GpuPolicy::Pin { index: 1 };
        let guard = EarlyStopGuard {
            target_metric: "val_loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.15,
            patience_steps: 10,
            plateau_epsilon: 1e-4,
            nan_patience: 3,
            min_warmup_steps: Some(5),
        };
        let policy_json = serde_json::to_string(&policy)?;
        let guard_json = serde_json::to_string(&guard)?;
        let audit_summary = AuditSummary {
            schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
            auditor_id: "manusift".to_owned(),
            auditor_version: Some("0.1.0".to_owned()),
            verdict: AuditVerdict::Pass,
            findings_total: 0,
            findings: Vec::new(),
            degraded_reason: None,
            duration_ms: 42,
        };
        let audit_json = serde_json::to_string(&audit_summary)?;
        let local_target_json = serde_json::to_string(&ExecTargetSpec::Local)?;
        let ssh_target_json = serde_json::to_string(&ExecTargetSpec::Ssh {
            profile: "gpu_node_1".to_owned(),
        })?;
        let lineage_cmd_fp = sha256_hex(b"v3-parent-cmd");
        let lineage_env_fp = sha256_hex(b"v3-parent-env");
        let lineage_diff_sha = sha256_hex(b"v3-parent-diff");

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
            raw.execute_batch(DDL_V3)?;
            raw.execute(
                "INSERT INTO schema_migrations (version, applied_at_ms, checksum) VALUES (3, 2000, ?1);",
                params![fnv1a_hex(DDL_V3.as_bytes())],
            )?;
            raw.execute_batch("PRAGMA user_version = 3;")?;

            raw.execute(
                "INSERT INTO workspaces (workspace_id, root_path, config_version, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5);",
                params!["ws_v3", "/workspace/v3", 2i64, 1000i64, 2000i64],
            )?;

            raw.execute(
                "INSERT INTO experiments (exp_id, workspace_id, name, idempotency_key, command_json, cwd_rel, env_json, target_kind, target_spec_json, timeout_secs, status, exit_code, os_pid, attempt_number, parent_exp_id, recovery_count, created_at_ms, started_at_ms, finished_at_ms, updated_at_ms, gpu_policy, guard_json) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, NULL, ?15, ?16, ?17, ?18, ?19, ?20, ?21);",
                params![
                    "exp_v3_parent",
                    "ws_v3",
                    "parent-train",
                    "idem-parent",
                    "[\"python\",\"train.py\"]",
                    "runs/parent",
                    "{\"SEED\":\"42\"}",
                    "local",
                    local_target_json,
                    1200i64,
                    "succeeded",
                    0i64,
                    4321i64,
                    1i64,
                    0i64,
                    2100i64,
                    2200i64,
                    2900i64,
                    2950i64,
                    policy_json,
                    guard_json,
                ],
            )?;

            raw.execute(
                "INSERT INTO experiments (exp_id, workspace_id, name, idempotency_key, command_json, cwd_rel, env_json, target_kind, target_spec_json, timeout_secs, status, exit_code, os_pid, attempt_number, parent_exp_id, recovery_count, created_at_ms, started_at_ms, finished_at_ms, updated_at_ms, gpu_policy, guard_json) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, NULL, NULL);",
                params![
                    "exp_v3_child",
                    "ws_v3",
                    "child-retry",
                    "idem-child",
                    "[\"python\",\"train.py\",\"--resume\"]",
                    "runs/child",
                    "{}",
                    "ssh",
                    ssh_target_json,
                    1800i64,
                    "orphaned",
                    137i64,
                    5432i64,
                    2i64,
                    "exp_v3_parent",
                    1i64,
                    3000i64,
                    3050i64,
                    3100i64,
                    3150i64,
                ],
            )?;

            raw.execute(
                "INSERT INTO experiments (exp_id, workspace_id, name, command_json, cwd_rel, env_json, target_kind, target_spec_json, timeout_secs, status, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12);",
                params![
                    "exp_v3_q_late",
                    "ws_v3",
                    "queued-late",
                    "[\"python\"]",
                    "runs/q2",
                    "{}",
                    "local",
                    local_target_json,
                    600i64,
                    "queued",
                    3500i64,
                    3500i64,
                ],
            )?;

            raw.execute(
                "INSERT INTO experiments (exp_id, workspace_id, name, command_json, cwd_rel, env_json, target_kind, target_spec_json, timeout_secs, status, created_at_ms, updated_at_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12);",
                params![
                    "exp_v3_q_early",
                    "ws_v3",
                    "queued-early",
                    "[\"python\"]",
                    "runs/q1",
                    "{}",
                    "local",
                    local_target_json,
                    600i64,
                    "queued",
                    3400i64,
                    3400i64,
                ],
            )?;

            raw.execute(
                "INSERT INTO experiment_events (exp_id, seq, from_status, to_status, reason, created_at_ms) VALUES (?1, 1, NULL, 'queued', 'created', 2100);",
                params!["exp_v3_parent"],
            )?;
            raw.execute(
                "INSERT INTO experiment_events (exp_id, seq, from_status, to_status, reason, created_at_ms) VALUES (?1, 2, 'queued', 'succeeded', 'finished', 2900);",
                params!["exp_v3_parent"],
            )?;
            raw.execute(
                "INSERT INTO experiment_events (exp_id, seq, from_status, to_status, reason, created_at_ms) VALUES (?1, 1, NULL, 'orphaned', 'worker_reaped', 3100);",
                params!["exp_v3_child"],
            )?;

            raw.execute(
                "INSERT INTO log_chunks (exp_id, stream, seq, raw_bytes, compacted_bytes, raw_line_count, compacted_line_count, has_fatal_trace, content_text, created_at_ms) VALUES (?1, 'stdout', 1, 80, 40, 2, 1, 0, 'v3 parent converged checkpoint_alpha', 2500);",
                params!["exp_v3_parent"],
            )?;
            raw.execute(
                "INSERT INTO log_chunks (exp_id, stream, seq, raw_bytes, compacted_bytes, raw_line_count, compacted_line_count, has_fatal_trace, content_text, created_at_ms) VALUES (?1, 'stderr', 1, 64, 32, 1, 1, 1, 'v3 child worker lost', 3080);",
                params!["exp_v3_child"],
            )?;

            raw.execute(
                "INSERT INTO metrics (exp_id, name, step, epoch, value_f64, special_value, unit, is_anomaly, source_seq, recorded_at_ms) VALUES (?1, 'val_loss', 100, 2, 0.142, NULL, 'nll', 0, 1, 2600);",
                params!["exp_v3_parent"],
            )?;
            raw.execute(
                "INSERT INTO metrics (exp_id, name, step, epoch, value_f64, special_value, unit, is_anomaly, source_seq, recorded_at_ms) VALUES (?1, 'grad_norm', 101, 2, NULL, 'nan', NULL, 1, 1, 2605);",
                params!["exp_v3_parent"],
            )?;

            raw.execute(
                "INSERT INTO audit_records (exp_id, schema_version, auditor_id, verdict, findings_total, summary_json, created_at_ms) VALUES (?1, ?2, 'manusift', 'pass', 0, ?3, 2950);",
                params![
                    "exp_v3_parent",
                    i64::from(AUDIT_SUMMARY_SCHEMA_VERSION),
                    audit_json,
                ],
            )?;

            raw.execute(
                "INSERT INTO run_artifacts (exp_id, path_rel, change_kind, size_bytes, sha256, mtime_ms, is_text, text_excerpt, recorded_at_ms) VALUES (?1, 'runs/parent/summary.txt', 'created', 512, NULL, 2900, 1, 'v3_artifact_sentinel converged', 2920);",
                params!["exp_v3_parent"],
            )?;

            raw.execute(
                "INSERT INTO repro_bookmarks (workspace_id, exp_id, kind, bookmark_key, note, payload_json, created_at_ms, updated_at_ms) VALUES (?1, ?2, 'best_run', 'v3_best', 'keep me', '{\"val_loss\":0.142}', 2960, 2970);",
                params!["ws_v3", "exp_v3_parent"],
            )?;

            raw.execute(
                "INSERT INTO run_lineage (exp_id, git_head, git_dirty, dirty_diff_sha256, diff_truncated, command_fingerprint, env_fingerprint, hyperparams_json, created_at_ms) VALUES (?1, '2c44daa9927bc09cec68ef47fea6100911e58a65', 1, ?2, 0, ?3, ?4, '{\"lr\":\"3e-4\"}', 2980);",
                params![
                    "exp_v3_parent",
                    lineage_diff_sha,
                    lineage_cmd_fp,
                    lineage_env_fp,
                ],
            )?;
        }

        let store = SqliteExperimentStore::open(&temp.path)?;
        assert_eq!(store.schema_version()?, 4);

        let ws_id = WorkspaceId::new("ws_v3")?;
        let parent_id = ExperimentId::new("exp_v3_parent")?;
        let child_id = ExperimentId::new("exp_v3_child")?;

        let parent = store
            .get_experiment(&parent_id)?
            .ok_or("expected exp_v3_parent preserved")?;
        assert_eq!(parent.name, "parent-train");
        assert_eq!(parent.idempotency_key.as_deref(), Some("idem-parent"));
        assert_eq!(parent.exit_code, Some(0));
        assert_eq!(parent.os_pid, Some(4321));
        assert_eq!(parent.started_at_ms, Some(2200));
        assert_eq!(parent.finished_at_ms, Some(2900));
        assert_eq!(store.get_experiment_gpu_policy(&parent_id)?, Some(policy));
        assert_eq!(store.get_experiment_guard(&parent_id)?, Some(guard));

        let child = store
            .get_experiment(&child_id)?
            .ok_or("expected exp_v3_child preserved")?;
        assert_eq!(child.parent_exp_id.as_ref(), Some(&parent_id));
        assert_eq!(child.attempt_number, 2);
        assert_eq!(child.recovery_count, 1);
        assert_eq!(
            child.target,
            ExecTargetSpec::Ssh {
                profile: "gpu_node_1".to_owned(),
            }
        );

        assert_eq!(store.list_experiment_events(&parent_id)?.len(), 2);
        assert_eq!(store.list_experiment_events(&child_id)?.len(), 1);
        let log_hits = store.search_logs_fts(&parent_id, "checkpoint_alpha", None, None, 10)?;
        assert_eq!(log_hits.len(), 1);
        assert_eq!(
            store
                .list_log_chunks(&child_id, None, None, 10, false)?
                .len(),
            1
        );
        let metrics = store.query_metrics(&MetricQuery {
            exp_id: parent_id.clone(),
            names: None,
            limit: 10,
        })?;
        assert_eq!(metrics.len(), 2);
        assert_eq!(store.get_latest_audit(&parent_id)?, Some(audit_summary));
        let art_hits = store.search_run_artifacts_fts(&ws_id, "v3_artifact_sentinel", 10)?;
        assert_eq!(art_hits.len(), 1);
        let bookmarks = store.list_repro_bookmarks(&ws_id, 10)?;
        assert_eq!(bookmarks.len(), 1);
        assert_eq!(bookmarks[0].exp_id.as_ref(), Some(&parent_id));
        let lineage = store
            .get_run_lineage(&parent_id)?
            .ok_or("expected run_lineage preserved")?;
        assert_eq!(lineage.command_fingerprint, lineage_cmd_fp);
        assert_eq!(
            lineage.hyperparams.get("lr").map(String::as_str),
            Some("3e-4")
        );

        let queued = store.list_queued_experiments(&ws_id, 10)?;
        assert_eq!(
            queued
                .iter()
                .map(|row| row.exp_id.as_str())
                .collect::<Vec<_>>(),
            vec!["exp_v3_q_early", "exp_v3_q_late"]
        );

        let slurm_exp = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new("exp_v4_slurm")?,
            workspace_id: ws_id.clone(),
            name: "slurm-run".to_owned(),
            idempotency_key: Some("idem-slurm".to_owned()),
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Slurm {
                profile: "h100".to_owned(),
                gpus: Some(2),
                time_limit_mins: Some(60),
            },
            timeout_secs: 600,
            attempt_number: 1,
            parent_exp_id: Some(parent_id.clone()),
            created_at_ms: 4000,
        })?;
        assert_eq!(
            slurm_exp.target,
            ExecTargetSpec::Slurm {
                profile: "h100".to_owned(),
                gpus: Some(2),
                time_limit_mins: Some(60),
            }
        );

        let container_exp = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new("exp_v4_container")?,
            workspace_id: ws_id.clone(),
            name: "container-run".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "eval.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "pytorch/pytorch:2.4.0".to_owned(),
                mounts: vec!["data".to_owned()],
                allow_network: false,
                cpus: Some(4),
            },
            timeout_secs: 600,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 4100,
        })?;
        assert_eq!(
            store.get_experiment(&container_exp.exp_id)?,
            Some(container_exp)
        );

        let asset = AssetCacheRecord {
            asset_id: "asset_v4_1".to_owned(),
            source_url: "https://example.com/weights.safetensors".to_owned(),
            sha256: sha256_hex(b"weights"),
            size_bytes: 1024,
            cache_path: ".siftrun/cache/asset_v4_1".to_owned(),
            created_at_ms: 4200,
            last_used_at_ms: 4200,
        };
        store.upsert_asset_cache(&asset)?;
        assert_eq!(store.get_asset_cache("asset_v4_1")?, Some(asset));

        let doc = PaperDocRecord {
            doc_id: "paper_v4".to_owned(),
            workspace_id: ws_id.clone(),
            source_kind: PaperSourceKind::Arxiv,
            source_ref: "2401.00001".to_owned(),
            title: Some("Migrated Paper".to_owned()),
            source_sha256: sha256_hex(b"paper-v4"),
            chunk_count: 1,
            claim_count: 1,
            imported_at_ms: 4300,
        };
        let chunks = vec![PaperChunkRecord {
            chunk_id: "chunk_v4_1".to_owned(),
            doc_id: "paper_v4".to_owned(),
            kind: PaperChunkKind::Equation,
            ordinal: 0,
            label: Some("eq:loss".to_owned()),
            title: "Objective".to_owned(),
            content: r"\mathcal{L} = \sum_i \ell_i".to_owned(),
            source_file: Some("main.tex".to_owned()),
            line_start: Some(42),
        }];
        let claims = vec![PaperClaimRecord {
            claim_id: "claim_v4_1".to_owned(),
            doc_id: "paper_v4".to_owned(),
            table_id: "tab:main".to_owned(),
            method_label: "Ours".to_owned(),
            metric_name: "acc".to_owned(),
            goal: GuardGoal::Max,
            expected_value: 92.5,
            tolerance: Some(0.2),
            unit: Some("%".to_owned()),
            dataset: Some("CIFAR-10".to_owned()),
            status: PaperClaimStatus::Unverified,
        }];
        store.replace_paper_doc_and_contents(&doc, &chunks, &claims)?;
        assert_eq!(store.get_paper_doc(&ws_id, "paper_v4")?, Some(doc));
        assert_eq!(
            store.search_paper_chunks_fts("paper_v4", r"\mathcal{L}", 5)?,
            chunks
        );
        drop(store);

        let mut raw = Connection::open(&temp.path)?;
        initialize_connection(&mut raw)?;
        let foreign_keys: i64 = raw.query_row("PRAGMA foreign_keys;", [], |row| row.get(0))?;
        assert_eq!(foreign_keys, 1);
        let user_version: i64 = raw.query_row("PRAGMA user_version;", [], |row| row.get(0))?;
        assert_eq!(user_version, 4);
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
        assert_eq!(versions, vec![1, 2, 3, 4]);
        let v4_checksum: String = raw.query_row(
            "SELECT checksum FROM schema_migrations WHERE version = 4;",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(v4_checksum, fnv1a_hex(DDL_V4.as_bytes()));

        let explain_details: Vec<String> = {
            let mut stmt = raw.prepare(
                "EXPLAIN QUERY PLAN \
                 SELECT exp_id FROM experiments \
                 WHERE workspace_id = ?1 AND status = 'queued' \
                 ORDER BY created_at_ms ASC, exp_id ASC LIMIT ?2;",
            )?;
            let rows = stmt.query_map(params!["ws_v3", 10i64], |row| row.get(3))?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            out
        };
        let combined_plan = explain_details.join(" | ");
        assert!(
            combined_plan.contains("idx_experiments_workspace_queued_fifo"),
            "expected queued FIFO index in query plan, got: {combined_plan}"
        );

        let fk_violations: i64 = raw.query_row(
            "SELECT COUNT(*) FROM pragma_foreign_key_check;",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(fk_violations, 0);
        let integrity: String = raw.query_row("PRAGMA integrity_check;", [], |row| row.get(0))?;
        assert_eq!(integrity, "ok");
        raw.execute_batch("INSERT INTO log_chunks_fts(log_chunks_fts) VALUES('integrity-check');")?;
        raw.execute_batch(
            "INSERT INTO run_artifacts_fts(run_artifacts_fts) VALUES('integrity-check');",
        )?;
        raw.execute_batch(
            "INSERT INTO paper_chunks_fts(paper_chunks_fts) VALUES('integrity-check');",
        )?;
        raw.execute(
            "UPDATE paper_chunks SET title = 'Updated Objective', content = 'revised content' WHERE chunk_id = 'chunk_v4_1';",
            [],
        )?;
        raw.execute_batch(
            "INSERT INTO paper_chunks_fts(paper_chunks_fts) VALUES('integrity-check');",
        )?;

        raw.execute(
            "DELETE FROM experiments WHERE exp_id = 'exp_v3_parent';",
            [],
        )?;
        let child_parent_after: Option<String> = raw.query_row(
            "SELECT parent_exp_id FROM experiments WHERE exp_id = 'exp_v3_child';",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(child_parent_after, None);
        let lineage_count: i64 = raw.query_row(
            "SELECT COUNT(*) FROM run_lineage WHERE exp_id = 'exp_v3_parent';",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(lineage_count, 0);
        let bookmark_exp_after: Option<String> = raw.query_row(
            "SELECT exp_id FROM repro_bookmarks WHERE bookmark_key = 'v3_best';",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(bookmark_exp_after, None);
        Ok(())
    }

    #[test]
    fn v4_migration_restores_foreign_keys_pragma_on_failure_and_rollback()
    -> Result<(), Box<dyn Error>> {
        let temp_ddl_fail = TempDb::new("v4_ddl_fail")?;
        {
            let mut raw = Connection::open(&temp_ddl_fail.path)?;
            raw.execute_batch("PRAGMA foreign_keys = ON;")?;
            raw.execute_batch(DDL_V1)?;
            raw.execute_batch(DDL_V2)?;
            raw.execute_batch(DDL_V3)?;
            raw.execute_batch("CREATE TABLE experiments_v4 (id INTEGER PRIMARY KEY);")?;
            raw.execute_batch("PRAGMA user_version = 3;")?;

            let err = initialize_connection(&mut raw)
                .err()
                .ok_or("expected colliding experiments_v4 table to fail migration")?;
            assert_eq!(err.code(), ErrorCode::StorageFailure);

            let fk_after: i64 = raw.query_row("PRAGMA foreign_keys;", [], |row| row.get(0))?;
            assert_eq!(fk_after, 1);
            let version_after: i64 = raw.query_row("PRAGMA user_version;", [], |row| row.get(0))?;
            assert_eq!(version_after, 3);
        }

        let temp_fk_fail = TempDb::new("v4_fk_fail")?;
        {
            let mut raw = Connection::open(&temp_fk_fail.path)?;
            raw.execute_batch("PRAGMA foreign_keys = OFF;")?;
            raw.execute_batch(DDL_V1)?;
            raw.execute_batch(DDL_V2)?;
            raw.execute_batch(DDL_V3)?;
            raw.execute(
                "INSERT INTO experiment_events (exp_id, seq, from_status, to_status, reason, created_at_ms) VALUES ('missing_exp', 1, NULL, 'queued', 'corrupt', 1000);",
                [],
            )?;
            raw.execute_batch("PRAGMA user_version = 3;")?;

            let err = initialize_connection(&mut raw)
                .err()
                .ok_or("expected foreign_key_check violation to fail v4 migration")?;
            assert_eq!(err.code(), ErrorCode::StorageFailure);
            assert!(err.to_string().contains("foreign_key_check"));

            let fk_after: i64 = raw.query_row("PRAGMA foreign_keys;", [], |row| row.get(0))?;
            assert_eq!(fk_after, 1);
            let version_after: i64 = raw.query_row("PRAGMA user_version;", [], |row| row.get(0))?;
            assert_eq!(version_after, 3);
        }
        Ok(())
    }

    #[test]
    fn reopen_of_v4_database_is_idempotent_and_future_version_v5_fails_closed()
    -> Result<(), Box<dyn Error>> {
        let temp = TempDb::new("reopen_v4")?;
        let first = SqliteExperimentStore::open(&temp.path)?;
        assert_eq!(first.schema_version()?, 4);
        drop(first);
        {
            let raw = Connection::open(&temp.path)?;
            raw.execute(
                "UPDATE schema_migrations SET applied_at_ms = 777 WHERE version = 4;",
                [],
            )?;
        }
        let second = SqliteExperimentStore::open(&temp.path)?;
        assert_eq!(second.schema_version()?, 4);
        drop(second);
        {
            let raw = Connection::open(&temp.path)?;
            let count: i64 =
                raw.query_row("SELECT COUNT(*) FROM schema_migrations;", [], |row| {
                    row.get(0)
                })?;
            assert_eq!(count, 4);
            let applied: i64 = raw.query_row(
                "SELECT applied_at_ms FROM schema_migrations WHERE version = 4;",
                [],
                |row| row.get(0),
            )?;
            assert_eq!(applied, 777);
            raw.execute_batch("PRAGMA user_version = 5;")?;
        }
        let err = SqliteExperimentStore::open(&temp.path)
            .err()
            .ok_or("expected future version 5 to fail closed")?;
        assert_eq!(err.code(), ErrorCode::StorageFailure);
        assert!(
            err.to_string()
                .contains("database schema version 5 exceeds supported version 4")
        );
        Ok(())
    }
}
