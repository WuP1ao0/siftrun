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

    let locked_version = read_user_version(&tx)?;
    if locked_version > SQLITE_SCHEMA_VERSION {
        return Err(CoreError::StorageFailure(format!(
            "database schema version {locked_version} exceeds supported version {SQLITE_SCHEMA_VERSION}"
        )));
    }
    if locked_version == 0 {
        tx.execute_batch(DDL_V1)
            .map_err(|err| sqlite_err("apply v1 schema DDL", err))?;

        let now_ms = SystemClock.now_epoch_ms();
        let checksum = fnv1a_hex(DDL_V1.as_bytes());
        tx.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at_ms, checksum) VALUES (?1, ?2, ?3);",
            params![i64::from(SQLITE_SCHEMA_VERSION), now_ms, checksum],
        )
        .map_err(|err| sqlite_err("record v1 schema migration", err))?;

        let set_version_sql = format!("PRAGMA user_version = {SQLITE_SCHEMA_VERSION};");
        tx.execute_batch(&set_version_sql)
            .map_err(|err| sqlite_err("set PRAGMA user_version", err))?;
    }

    tx.commit()
        .map_err(|err| sqlite_err("commit migration transaction", err))?;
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
