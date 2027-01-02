use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::path::Path;
use std::str::FromStr;
use std::sync::{Mutex, MutexGuard};

use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, Row, TransactionBehavior, params, params_from_iter};
use siftrun_core::{
    ArtifactChangeKind, ArtifactEntry, ArtifactRef, AssetCacheRecord, AuditSummary,
    CompressionStats, CoreError, EarlyStopGuard, ExecTargetSpec, ExperimentBrief,
    ExperimentEventRecord, ExperimentId, ExperimentRecord, ExperimentStatus, ExperimentStore,
    ExtractedMetric, GpuPolicy, GuardGoal, LogChunkRecord, LogStream, MAX_LOG_LIMIT, MetricQuery,
    MetricRecord, MetricSpecialValue, NewExperiment, NewLogChunk, PaperChunkKind, PaperChunkRecord,
    PaperClaimRecord, PaperClaimStatus, PaperDocRecord, PaperSourceKind, ReproBookmark,
    ReproBookmarkKind, RunLineage, StatusCounts, StatusTransition, WorkspaceId, WorkspaceRecord,
    validate_env_map, validate_experiment_name, validate_relative_path, validate_timeout_secs,
};

use crate::error::{
    corrupted_row, i64_to_i32, i64_to_u32, i64_to_u64, i64_to_usize, json_err, lock_poisoned_err,
    sqlite_err, u32_to_i64, u64_to_i64, usize_to_i64,
};
use crate::fts::{
    contains_ignore_ascii_case, extract_search_terms, format_fts5_query,
    matches_all_lowercase_terms, matches_all_terms_ignore_ascii_case,
    partition_exact_substring_terms, partition_search_terms,
};
use crate::migration::{initialize_connection, read_user_version};

const EXPERIMENT_COLUMNS: &str = "\
    exp_id, workspace_id, name, idempotency_key, command_json, cwd_rel, env_json, \
    target_spec_json, timeout_secs, status, exit_code, os_pid, attempt_number, \
    parent_exp_id, recovery_count, created_at_ms, started_at_ms, finished_at_ms, updated_at_ms";

const LOG_CHUNK_COLUMNS: &str = "\
    chunk_id, exp_id, stream, seq, raw_bytes, compacted_bytes, raw_line_count, \
    compacted_line_count, has_fatal_trace, content_text, artifact_ref, created_at_ms";

const MAX_SQL_EXCLUDED_IDS: usize = 512;
const MAX_SQL_ASCII_TERM_PREDICATES: usize = 256;
const MAX_ARTIFACT_QUERY_LIMIT: u32 = 512;

const ARTIFACT_ENTRY_COLUMNS: &str = "\
    a.path_rel, a.change_kind, a.size_bytes, a.sha256, a.mtime_ms, a.is_text, a.text_excerpt";
const REPRO_BOOKMARK_COLUMNS: &str = "\
    workspace_id, exp_id, kind, bookmark_key, note, payload_json, created_at_ms, updated_at_ms";
const RUN_LINEAGE_COLUMNS: &str = "\
    exp_id, git_head, git_dirty, dirty_diff_sha256, diff_truncated, \
    command_fingerprint, env_fingerprint, hyperparams_json, created_at_ms";
const ASSET_CACHE_COLUMNS: &str = "\
    asset_id, source_url, sha256, size_bytes, cache_path, created_at_ms, last_used_at_ms";
const PAPER_DOC_COLUMNS: &str = "\
    doc_id, workspace_id, source_kind, source_ref, title, source_sha256, \
    chunk_count, claim_count, imported_at_ms";
const PAPER_CHUNK_COLUMNS: &str = "\
    chunk_id, doc_id, kind, ordinal, label, title, content, source_file, line_start";
const PAPER_CHUNK_JOIN_COLUMNS: &str = "\
    pc.chunk_id, pc.doc_id, pc.kind, pc.ordinal, pc.label, pc.title, \
    pc.content, pc.source_file, pc.line_start";
const PAPER_CLAIM_COLUMNS: &str = "\
    claim_id, doc_id, table_id, method_label, metric_name, goal, \
    expected_value, tolerance, unit, dataset, status";

const LATEST_SERIES_AND_ANOMALIES_SQL: &str = "\
    SELECT m.metric_id, m.exp_id, m.name, m.step, m.epoch, m.value_f64, m.special_value, \
           m.unit, m.is_anomaly, m.source_seq, m.recorded_at_ms \
    FROM metrics m \
    INNER JOIN ( \
        SELECT MAX(metric_id) AS keep_id \
        FROM metrics \
        WHERE exp_id = ?1 \
        GROUP BY name \
        UNION \
        SELECT MAX(metric_id) AS keep_id \
        FROM metrics \
        WHERE exp_id = ?1 AND is_anomaly = 1 \
        GROUP BY name \
    ) k ON m.metric_id = k.keep_id \
    ORDER BY m.metric_id DESC;";

const EARLIEST_SERIES_SQL: &str = "\
    SELECT m.metric_id, m.exp_id, m.name, m.step, m.epoch, m.value_f64, m.special_value, \
           m.unit, m.is_anomaly, m.source_seq, m.recorded_at_ms \
    FROM metrics m \
    INNER JOIN ( \
        SELECT MIN(metric_id) AS keep_id \
        FROM metrics \
        WHERE exp_id = ?1 \
        GROUP BY name \
    ) k ON m.metric_id = k.keep_id \
    ORDER BY m.metric_id ASC;";

pub struct SqliteExperimentStore {
    conn: Mutex<Connection>,
}

impl fmt::Debug for SqliteExperimentStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SqliteExperimentStore")
            .finish_non_exhaustive()
    }
}

impl SqliteExperimentStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|err| {
                CoreError::StorageFailure(format!(
                    "failed to create sqlite parent directory {}: {err}",
                    parent.display()
                ))
            })?;
        }
        let mut conn =
            Connection::open(path_ref).map_err(|err| sqlite_err("open sqlite database", err))?;
        initialize_connection(&mut conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn open_in_memory() -> Result<Self, CoreError> {
        let mut conn = Connection::open_in_memory()
            .map_err(|err| sqlite_err("open in-memory sqlite database", err))?;
        initialize_connection(&mut conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn lock_conn(&self) -> Result<MutexGuard<'_, Connection>, CoreError> {
        self.conn.lock().map_err(|_| lock_poisoned_err())
    }
}

impl ExperimentStore for SqliteExperimentStore {
    fn schema_version(&self) -> Result<u32, CoreError> {
        let conn = self.lock_conn()?;
        read_user_version(&conn)
    }

    fn ensure_workspace(&self, record: &WorkspaceRecord) -> Result<(), CoreError> {
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO workspaces (workspace_id, root_path, config_version, created_at_ms, updated_at_ms) \
             VALUES (?1, ?2, ?3, ?4, ?5) \
             ON CONFLICT(workspace_id) DO UPDATE SET \
                 root_path = excluded.root_path, \
                 config_version = excluded.config_version, \
                 updated_at_ms = excluded.updated_at_ms;",
            params![
                record.workspace_id.as_str(),
                record.root_path.as_str(),
                u32_to_i64(record.config_version),
                record.created_at_ms,
                record.updated_at_ms,
            ],
        )
        .map_err(|err| sqlite_err("upsert workspace", err))?;
        Ok(())
    }

    fn create_experiment(&self, exp: &NewExperiment) -> Result<ExperimentRecord, CoreError> {
        validate_experiment_name(&exp.name)?;
        if exp.command.is_empty() {
            return Err(CoreError::InvalidInput(
                "experiment command must not be empty".to_owned(),
            ));
        }
        let cwd_rel = validate_relative_path(&exp.cwd_rel)?;
        validate_env_map(&exp.env)?;
        validate_timeout_secs(exp.timeout_secs)?;
        exp.target.validate()?;
        if exp.attempt_number == 0 {
            return Err(CoreError::InvalidInput(
                "attempt_number must be at least 1".to_owned(),
            ));
        }
        if let Some(key) = exp.idempotency_key.as_deref()
            && key.trim().is_empty()
        {
            return Err(CoreError::InvalidInput(
                "idempotency_key must not be empty".to_owned(),
            ));
        }

        let command_json = serde_json::to_string(&exp.command)
            .map_err(|err| json_err("serialize command", err))?;
        let env_json =
            serde_json::to_string(&exp.env).map_err(|err| json_err("serialize env", err))?;
        let target_spec_json = serde_json::to_string(&exp.target)
            .map_err(|err| json_err("serialize target_spec", err))?;
        let timeout_secs_i64 = u64_to_i64("timeout_secs", exp.timeout_secs)?;

        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| sqlite_err("begin create_experiment transaction", err))?;

        if let Some(key) = exp.idempotency_key.as_deref()
            && let Some(existing) = query_by_idempotency_key(&tx, &exp.workspace_id, key)?
        {
            tx.commit()
                .map_err(|err| sqlite_err("commit deduplicated create_experiment", err))?;
            return Ok(existing);
        }

        tx.execute(
            "INSERT INTO experiments ( \
                 exp_id, workspace_id, name, idempotency_key, command_json, cwd_rel, env_json, \
                 target_kind, target_spec_json, timeout_secs, status, exit_code, os_pid, \
                 attempt_number, parent_exp_id, recovery_count, created_at_ms, started_at_ms, \
                 finished_at_ms, updated_at_ms \
             ) VALUES ( \
                 ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, NULL, NULL, ?12, ?13, 0, ?14, NULL, NULL, ?14 \
             );",
            params![
                exp.exp_id.as_str(),
                exp.workspace_id.as_str(),
                exp.name.as_str(),
                exp.idempotency_key.as_deref(),
                command_json.as_str(),
                cwd_rel.as_str(),
                env_json.as_str(),
                exp.target.kind().as_str(),
                target_spec_json.as_str(),
                timeout_secs_i64,
                ExperimentStatus::Queued.as_str(),
                u32_to_i64(exp.attempt_number),
                exp.parent_exp_id.as_ref().map(ExperimentId::as_str),
                exp.created_at_ms,
            ],
        )
        .map_err(|err| sqlite_err("insert experiment", err))?;

        tx.execute(
            "INSERT INTO experiment_events (exp_id, seq, from_status, to_status, reason, created_at_ms) \
             VALUES (?1, 1, NULL, ?2, ?3, ?4);",
            params![
                exp.exp_id.as_str(),
                ExperimentStatus::Queued.as_str(),
                "experiment_created",
                exp.created_at_ms,
            ],
        )
        .map_err(|err| sqlite_err("insert initial experiment event", err))?;

        let record = query_experiment_by_id(&tx, &exp.exp_id)?.ok_or_else(|| {
            CoreError::StorageFailure(format!(
                "inserted experiment could not be read back: {}",
                exp.exp_id
            ))
        })?;

        tx.commit()
            .map_err(|err| sqlite_err("commit create_experiment transaction", err))?;
        Ok(record)
    }

    fn find_by_idempotency_key(
        &self,
        workspace_id: &WorkspaceId,
        key: &str,
    ) -> Result<Option<ExperimentRecord>, CoreError> {
        let conn = self.lock_conn()?;
        query_by_idempotency_key(&conn, workspace_id, key)
    }

    fn get_experiment(&self, exp_id: &ExperimentId) -> Result<Option<ExperimentRecord>, CoreError> {
        let conn = self.lock_conn()?;
        query_experiment_by_id(&conn, exp_id)
    }

    fn list_experiments(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<ExperimentBrief>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT exp_id, name, status, exit_code, updated_at_ms \
                 FROM experiments \
                 WHERE workspace_id = ?1 \
                 ORDER BY updated_at_ms DESC, created_at_ms DESC, exp_id DESC \
                 LIMIT ?2;",
            )
            .map_err(|err| sqlite_err("prepare list_experiments", err))?;

        let mut rows = stmt
            .query(params![workspace_id.as_str(), u32_to_i64(limit)])
            .map_err(|err| sqlite_err("query list_experiments", err))?;

        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| sqlite_err("iterate list_experiments", err))?
        {
            out.push(decode_experiment_brief(row)?);
        }
        Ok(out)
    }

    fn transition_status(
        &self,
        transition: &StatusTransition,
    ) -> Result<ExperimentRecord, CoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| sqlite_err("begin transition_status transaction", err))?;

        let current_status_str: Option<String> = tx
            .query_row(
                "SELECT status FROM experiments WHERE exp_id = ?1;",
                params![transition.exp_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| sqlite_err("query experiment status", err))?;

        let Some(current_status_str) = current_status_str else {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {}",
                transition.exp_id
            )));
        };

        let current_status = ExperimentStatus::from_str(&current_status_str)
            .map_err(|err| corrupted_row("experiments.status", err.to_string()))?;

        if current_status != transition.expected_from {
            return Err(CoreError::InvalidStateTransition {
                from: current_status.as_str().to_owned(),
                to: transition.to_status.as_str().to_owned(),
                reason: format!(
                    "optimistic lock mismatch: expected {}, actual {}",
                    transition.expected_from, current_status
                ),
            });
        }

        if !current_status.can_transition_to(transition.to_status) {
            return Err(CoreError::InvalidStateTransition {
                from: current_status.as_str().to_owned(),
                to: transition.to_status.as_str().to_owned(),
                reason: format!(
                    "state machine forbids transition from {} to {}",
                    current_status, transition.to_status
                ),
            });
        }

        let mark_started = i64::from(transition.to_status == ExperimentStatus::Running);
        let mark_finished = i64::from(transition.to_status.is_terminal());
        let inc_recovery = i64::from(transition.to_status == ExperimentStatus::Orphaned);
        let os_pid_i64 = transition.os_pid.map(u32_to_i64);
        let exit_code_i64 = transition.exit_code.map(i64::from);

        let updated = tx
            .execute(
                "UPDATE experiments \
                 SET status = ?1, \
                     exit_code = COALESCE(?2, exit_code), \
                     os_pid = COALESCE(?3, os_pid), \
                     started_at_ms = CASE WHEN ?4 = 1 THEN COALESCE(started_at_ms, ?5) ELSE started_at_ms END, \
                     finished_at_ms = CASE WHEN ?6 = 1 THEN ?5 ELSE finished_at_ms END, \
                     recovery_count = recovery_count + CASE WHEN ?7 = 1 THEN 1 ELSE 0 END, \
                     updated_at_ms = ?5 \
                 WHERE exp_id = ?8 AND status = ?9;",
                params![
                    transition.to_status.as_str(),
                    exit_code_i64,
                    os_pid_i64,
                    mark_started,
                    transition.now_ms,
                    mark_finished,
                    inc_recovery,
                    transition.exp_id.as_str(),
                    transition.expected_from.as_str(),
                ],
            )
            .map_err(|err| sqlite_err("update experiment status", err))?;

        if updated != 1 {
            return Err(CoreError::InvalidStateTransition {
                from: transition.expected_from.as_str().to_owned(),
                to: transition.to_status.as_str().to_owned(),
                reason: "concurrent status modification detected".to_owned(),
            });
        }

        tx.execute(
            "INSERT INTO experiment_events (exp_id, seq, from_status, to_status, reason, created_at_ms) \
             VALUES ( \
                 ?1, \
                 (SELECT COALESCE(MAX(seq), 0) + 1 FROM experiment_events WHERE exp_id = ?1), \
                 ?2, ?3, ?4, ?5 \
             );",
            params![
                transition.exp_id.as_str(),
                current_status.as_str(),
                transition.to_status.as_str(),
                transition.reason.as_str(),
                transition.now_ms,
            ],
        )
        .map_err(|err| sqlite_err("insert transition experiment event", err))?;

        let record = query_experiment_by_id(&tx, &transition.exp_id)?.ok_or_else(|| {
            CoreError::StorageFailure(format!(
                "transitioned experiment could not be read back: {}",
                transition.exp_id
            ))
        })?;

        tx.commit()
            .map_err(|err| sqlite_err("commit transition_status transaction", err))?;
        if transition.to_status.is_terminal() {
            try_truncate_wal_checkpoint(&conn);
        }
        Ok(record)
    }

    fn set_experiment_pid(
        &self,
        exp_id: &ExperimentId,
        os_pid: u32,
        now_ms: i64,
    ) -> Result<(), CoreError> {
        let conn = self.lock_conn()?;
        let updated = conn
            .execute(
                "UPDATE experiments SET os_pid = ?1, updated_at_ms = ?2 WHERE exp_id = ?3;",
                params![u32_to_i64(os_pid), now_ms, exp_id.as_str()],
            )
            .map_err(|err| sqlite_err("update experiment pid", err))?;
        if updated == 0 {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        }
        Ok(())
    }

    fn list_experiment_events(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Vec<ExperimentEventRecord>, CoreError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT event_id, exp_id, seq, from_status, to_status, reason, created_at_ms \
                 FROM experiment_events \
                 WHERE exp_id = ?1 \
                 ORDER BY seq ASC, event_id ASC;",
            )
            .map_err(|err| sqlite_err("prepare list_experiment_events", err))?;

        let mut rows = stmt
            .query(params![exp_id.as_str()])
            .map_err(|err| sqlite_err("query list_experiment_events", err))?;

        let mut events = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| sqlite_err("iterate list_experiment_events", err))?
        {
            events.push(decode_experiment_event(row)?);
        }
        Ok(events)
    }

    fn append_log_chunk(&self, chunk: &NewLogChunk) -> Result<LogChunkRecord, CoreError> {
        let seq_i64 = u64_to_i64("log_chunks.seq", chunk.seq)?;
        let raw_bytes_i64 = usize_to_i64("log_chunks.raw_bytes", chunk.raw_bytes)?;
        let compacted_bytes_i64 =
            usize_to_i64("log_chunks.compacted_bytes", chunk.compacted_bytes)?;
        let raw_line_count_i64 = usize_to_i64("log_chunks.raw_line_count", chunk.raw_line_count)?;
        let compacted_line_count_i64 = usize_to_i64(
            "log_chunks.compacted_line_count",
            chunk.compacted_line_count,
        )?;
        let fatal_flag = i64::from(chunk.has_fatal_trace);

        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO log_chunks ( \
                 exp_id, stream, seq, raw_bytes, compacted_bytes, \
                 raw_line_count, compacted_line_count, has_fatal_trace, \
                 content_text, artifact_ref, created_at_ms \
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11);",
            params![
                chunk.exp_id.as_str(),
                chunk.stream.as_str(),
                seq_i64,
                raw_bytes_i64,
                compacted_bytes_i64,
                raw_line_count_i64,
                compacted_line_count_i64,
                fatal_flag,
                chunk.content_text.as_str(),
                chunk.artifact_ref.as_ref().map(ArtifactRef::as_str),
                chunk.created_at_ms,
            ],
        )
        .map_err(|err| sqlite_err("insert log chunk", err))?;

        let chunk_id = conn.last_insert_rowid();
        Ok(LogChunkRecord {
            chunk_id,
            exp_id: chunk.exp_id.clone(),
            stream: chunk.stream,
            seq: chunk.seq,
            raw_bytes: chunk.raw_bytes,
            compacted_bytes: chunk.compacted_bytes,
            raw_line_count: chunk.raw_line_count,
            compacted_line_count: chunk.compacted_line_count,
            has_fatal_trace: chunk.has_fatal_trace,
            content_text: chunk.content_text.clone(),
            artifact_ref: chunk.artifact_ref.clone(),
            created_at_ms: chunk.created_at_ms,
        })
    }

    fn search_logs_fts(
        &self,
        exp_id: &ExperimentId,
        query: &str,
        stream: Option<LogStream>,
        after_seq: Option<u64>,
        limit: u32,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let terms = extract_search_terms(query);
        let Some(escaped_query) = format_fts5_query(&terms) else {
            return Ok(Vec::new());
        };
        let limit_usize = i64_to_usize("search_logs_fts.limit", u32_to_i64(limit))?;
        let after_seq_i64 = match after_seq {
            Some(seq) => Some(u64_to_i64("after_seq", seq)?),
            None => None,
        };
        let stream_str = stream.map(LogStream::as_str);

        let fts_plan = build_fts_sql_plan(&FtsSearchParams {
            escaped_query: &escaped_query,
            exp_id,
            stream: stream_str,
            after_seq: after_seq_i64,
            terms: &terms,
            limit,
        });
        let needs_rust_exact_filter = !fts_plan.rust_ascii_exact_terms.is_empty()
            || !fts_plan.rust_unicode_exact_terms.is_empty();

        let conn = self.lock_conn()?;
        let mut chunks = {
            let mut stmt = conn
                .prepare(&fts_plan.sql)
                .map_err(|err| sqlite_err("prepare search_logs_fts", err))?;

            let mut rows = stmt
                .query(params_from_iter(fts_plan.bound_values.iter()))
                .map_err(|err| sqlite_err("query search_logs_fts", err))?;

            let mut matched = Vec::new();
            while let Some(row) = rows
                .next()
                .map_err(|err| sqlite_err("iterate search_logs_fts", err))?
            {
                if needs_rust_exact_filter {
                    let content_text = row
                        .get_ref(9)
                        .map_err(|err| sqlite_err("read fts log_chunks.content_text", err))?
                        .as_str()
                        .map_err(|err| corrupted_row("log_chunks.content_text", err.to_string()))?;

                    if !fts_plan.rust_ascii_exact_terms.is_empty()
                        && !matches_all_terms_ignore_ascii_case(
                            content_text,
                            &fts_plan.rust_ascii_exact_terms,
                        )
                    {
                        continue;
                    }
                    if !fts_plan.rust_unicode_exact_terms.is_empty()
                        && !matches_all_lowercase_terms(
                            content_text,
                            &fts_plan.rust_unicode_exact_terms,
                        )
                    {
                        continue;
                    }
                }
                matched.push(decode_log_chunk(row)?);
                if matched.len() >= limit_usize {
                    break;
                }
            }
            matched
        };

        let max_seq = if chunks.len() >= limit_usize {
            match chunks.last().map(|c| c.seq) {
                Some(seq) => Some(u64_to_i64("max_seq", seq)?),
                None => None,
            }
        } else {
            None
        };

        let fts_keys: Vec<(u64, i64)> = chunks.iter().map(|c| (c.seq, c.chunk_id)).collect();
        let fallback_params = FallbackSearchParams {
            exp_id,
            stream: stream_str,
            after_seq: after_seq_i64,
            max_seq,
            terms: &terms,
            fts_keys: &fts_keys,
            limit: limit_usize,
        };
        let fallback_hits = search_logs_substring_fallback(&conn, &fallback_params)?;

        if !fallback_hits.is_empty() {
            chunks.extend(fallback_hits);
            chunks.sort_by_key(|c| (c.seq, c.chunk_id));
            chunks.truncate(limit_usize);
        }
        Ok(chunks)
    }

    fn list_log_chunks(
        &self,
        exp_id: &ExperimentId,
        stream: Option<LogStream>,
        after_seq: Option<u64>,
        limit: u32,
        tail: bool,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let after_seq_i64 = match after_seq {
            Some(seq) => Some(u64_to_i64("after_seq", seq)?),
            None => None,
        };
        let stream_str = stream.map(LogStream::as_str);

        let order_clause = if tail {
            "ORDER BY seq DESC, chunk_id DESC"
        } else {
            "ORDER BY seq ASC, chunk_id ASC"
        };

        let sql = format!(
            "SELECT {LOG_CHUNK_COLUMNS} \
             FROM log_chunks \
             WHERE exp_id = ?1 \
               AND (?2 IS NULL OR stream = ?2) \
               AND (?3 IS NULL OR seq > ?3) \
             {order_clause} \
             LIMIT ?4;"
        );

        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|err| sqlite_err("prepare list_log_chunks", err))?;

        let mut rows = stmt
            .query(params![
                exp_id.as_str(),
                stream_str,
                after_seq_i64,
                u32_to_i64(limit),
            ])
            .map_err(|err| sqlite_err("query list_log_chunks", err))?;

        let mut chunks = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| sqlite_err("iterate list_log_chunks", err))?
        {
            chunks.push(decode_log_chunk(row)?);
        }
        if tail {
            chunks.reverse();
        }
        Ok(chunks)
    }

    fn log_compression_stats(&self, exp_id: &ExperimentId) -> Result<CompressionStats, CoreError> {
        let conn = self.lock_conn()?;
        let (raw_i64, compacted_i64, fatal_i64): (i64, i64, i64) = conn
            .query_row(
                "SELECT \
                     COALESCE(SUM(raw_bytes), 0), \
                     COALESCE(SUM(compacted_bytes), 0), \
                     COALESCE(MAX(has_fatal_trace), 0) \
                 FROM log_chunks \
                 WHERE exp_id = ?1;",
                params![exp_id.as_str()],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .map_err(|err| sqlite_err("query log_compression_stats", err))?;

        let raw_bytes = i64_to_u64("log_chunks.raw_bytes_sum", raw_i64)?;
        let compacted_bytes = i64_to_u64("log_chunks.compacted_bytes_sum", compacted_i64)?;
        Ok(CompressionStats::from_totals(
            raw_bytes,
            compacted_bytes,
            fatal_i64 != 0,
        ))
    }

    fn record_metrics(
        &self,
        exp_id: &ExperimentId,
        source_seq: u64,
        recorded_at_ms: i64,
        metrics: &[ExtractedMetric],
    ) -> Result<(), CoreError> {
        if metrics.is_empty() {
            return Ok(());
        }
        let source_seq_i64 = u64_to_i64("metrics.source_seq", source_seq)?;

        let mut normalized = Vec::with_capacity(metrics.len());
        for metric in metrics {
            normalized.push(normalize_metric_for_storage(metric)?);
        }

        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| sqlite_err("begin record_metrics transaction", err))?;

        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO metrics ( \
                         exp_id, name, step, epoch, value_f64, special_value, \
                         unit, is_anomaly, source_seq, recorded_at_ms \
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10);",
                )
                .map_err(|err| sqlite_err("prepare insert metric", err))?;

            for item in &normalized {
                stmt.execute(params![
                    exp_id.as_str(),
                    item.name,
                    item.step,
                    item.epoch,
                    item.value_f64,
                    item.special_value.map(MetricSpecialValue::as_str),
                    item.unit,
                    i64::from(item.is_anomaly),
                    source_seq_i64,
                    recorded_at_ms,
                ])
                .map_err(|err| sqlite_err("insert metric", err))?;
            }
        }

        tx.commit()
            .map_err(|err| sqlite_err("commit record_metrics transaction", err))?;
        Ok(())
    }

    fn query_metrics(&self, query: &MetricQuery) -> Result<Vec<MetricRecord>, CoreError> {
        if query.limit == 0 {
            return Ok(Vec::new());
        }
        let expanded_names = match &query.names {
            Some(names) => {
                let expanded = expand_metric_query_names(names);
                if expanded.is_empty() {
                    return Ok(Vec::new());
                }
                Some(expanded)
            }
            None => None,
        };

        let limit_usize = i64_to_usize("query_metrics.limit", u32_to_i64(query.limit))?;
        let plan = build_metrics_sql_plan_with_expanded(
            &query.exp_id,
            expanded_names.as_deref(),
            query.limit,
        );
        let conn = self.lock_conn()?;
        let mut out = execute_metrics_plan(
            &conn,
            &plan,
            "prepare query_metrics",
            "query metrics",
            "iterate query_metrics",
        )?;

        if out.len() == limit_usize {
            let required =
                query_latest_series_and_anomalies(&conn, &query.exp_id, expanded_names.as_deref())?;
            let anchors = if query.limit > MAX_LOG_LIMIT {
                query_earliest_series(&conn, &query.exp_id, expanded_names.as_deref())?
            } else {
                Vec::new()
            };
            return Ok(merge_retained_metrics(out, required, anchors, limit_usize));
        }

        out.reverse();
        Ok(out)
    }

    fn record_audit(
        &self,
        exp_id: &ExperimentId,
        summary: &AuditSummary,
        created_at_ms: i64,
    ) -> Result<(), CoreError> {
        let summary_json = serde_json::to_string(summary)
            .map_err(|err| json_err("serialize audit summary", err))?;

        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO audit_records ( \
                 exp_id, schema_version, auditor_id, verdict, findings_total, summary_json, created_at_ms \
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7);",
            params![
                exp_id.as_str(),
                u32_to_i64(summary.schema_version),
                summary.auditor_id.as_str(),
                summary.verdict.as_str(),
                u32_to_i64(summary.findings_total),
                summary_json.as_str(),
                created_at_ms,
            ],
        )
        .map_err(|err| sqlite_err("insert audit record", err))?;
        Ok(())
    }

    fn get_latest_audit(&self, exp_id: &ExperimentId) -> Result<Option<AuditSummary>, CoreError> {
        let conn = self.lock_conn()?;
        let summary_json: Option<String> = conn
            .query_row(
                "SELECT summary_json \
                 FROM audit_records \
                 WHERE exp_id = ?1 \
                 ORDER BY created_at_ms DESC, audit_id DESC \
                 LIMIT 1;",
                params![exp_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| sqlite_err("query latest audit record", err))?;

        match summary_json {
            None => Ok(None),
            Some(json) => {
                let parsed: AuditSummary = serde_json::from_str(&json)
                    .map_err(|err| json_err("deserialize audit summary", err))?;
                Ok(Some(parsed))
            }
        }
    }

    fn mark_stale_running_as_orphaned(
        &self,
        workspace_id: &WorkspaceId,
        exp_id: Option<&ExperimentId>,
        reason: &str,
        now_ms: i64,
    ) -> Result<Vec<ExperimentId>, CoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| sqlite_err("begin mark_stale_running_as_orphaned transaction", err))?;

        let stale_ids = {
            let mut stmt = tx
                .prepare(
                    "SELECT exp_id \
                     FROM experiments \
                     WHERE workspace_id = ?1 \
                       AND status = 'running' \
                       AND (?2 IS NULL OR exp_id = ?2) \
                     ORDER BY created_at_ms ASC, exp_id ASC;",
                )
                .map_err(|err| sqlite_err("prepare stale running query", err))?;

            let mut rows = stmt
                .query(params![
                    workspace_id.as_str(),
                    exp_id.map(ExperimentId::as_str),
                ])
                .map_err(|err| sqlite_err("query stale running experiments", err))?;

            let mut ids = Vec::new();
            while let Some(row) = rows
                .next()
                .map_err(|err| sqlite_err("iterate stale running experiments", err))?
            {
                let raw_id: String = row
                    .get(0)
                    .map_err(|err| sqlite_err("read stale exp_id", err))?;
                let parsed = ExperimentId::new(raw_id)
                    .map_err(|err| corrupted_row("experiments.exp_id", err.to_string()))?;
                ids.push(parsed);
            }
            ids
        };

        let mut recovered = Vec::with_capacity(stale_ids.len());
        for stale_id in stale_ids {
            let updated = tx
                .execute(
                    "UPDATE experiments \
                     SET status = 'orphaned', \
                         finished_at_ms = ?1, \
                         recovery_count = recovery_count + 1, \
                         updated_at_ms = ?1 \
                     WHERE exp_id = ?2 AND status = 'running';",
                    params![now_ms, stale_id.as_str()],
                )
                .map_err(|err| sqlite_err("mark running experiment orphaned", err))?;

            if updated == 1 {
                tx.execute(
                    "INSERT INTO experiment_events (exp_id, seq, from_status, to_status, reason, created_at_ms) \
                     VALUES ( \
                         ?1, \
                         (SELECT COALESCE(MAX(seq), 0) + 1 FROM experiment_events WHERE exp_id = ?1), \
                         'running', 'orphaned', ?2, ?3 \
                     );",
                    params![stale_id.as_str(), reason, now_ms],
                )
                .map_err(|err| sqlite_err("insert orphan recovery event", err))?;
                recovered.push(stale_id);
            }
        }

        tx.commit()
            .map_err(|err| sqlite_err("commit mark_stale_running_as_orphaned transaction", err))?;
        if !recovered.is_empty() {
            try_truncate_wal_checkpoint(&conn);
        }
        Ok(recovered)
    }

    fn workspace_counts(&self, workspace_id: &WorkspaceId) -> Result<StatusCounts, CoreError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT status, COUNT(*) \
                 FROM experiments \
                 WHERE workspace_id = ?1 \
                 GROUP BY status;",
            )
            .map_err(|err| sqlite_err("prepare workspace_counts", err))?;

        let mut rows = stmt
            .query(params![workspace_id.as_str()])
            .map_err(|err| sqlite_err("query workspace_counts", err))?;

        let mut counts = StatusCounts::default();
        while let Some(row) = rows
            .next()
            .map_err(|err| sqlite_err("iterate workspace_counts", err))?
        {
            let status_str: String = row
                .get(0)
                .map_err(|err| sqlite_err("read status count key", err))?;
            let count_i64: i64 = row
                .get(1)
                .map_err(|err| sqlite_err("read status count value", err))?;
            let count = i64_to_u64("status_count", count_i64)?;
            let status = ExperimentStatus::from_str(&status_str)
                .map_err(|err| corrupted_row("experiments.status", err.to_string()))?;
            match status {
                ExperimentStatus::Queued => counts.queued = count,
                ExperimentStatus::Running => counts.running = count,
                ExperimentStatus::Succeeded => counts.succeeded = count,
                ExperimentStatus::Failed => counts.failed = count,
                ExperimentStatus::Cancelled => counts.cancelled = count,
                ExperimentStatus::Orphaned => counts.orphaned = count,
                ExperimentStatus::TimedOut => counts.timed_out = count,
            }
        }
        Ok(counts)
    }

    fn record_run_artifacts(
        &self,
        exp_id: &ExperimentId,
        entries: &[ArtifactEntry],
        now_ms: i64,
    ) -> Result<(), CoreError> {
        let mut normalized = Vec::with_capacity(entries.len());
        for entry in entries {
            let mut candidate = entry.clone();
            candidate.normalize_and_cap()?;
            candidate.validate()?;
            normalized.push(candidate);
        }
        if normalized.is_empty() {
            return Ok(());
        }

        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| sqlite_err("begin record_run_artifacts transaction", err))?;
        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO run_artifacts ( \
                         exp_id, path_rel, change_kind, size_bytes, sha256, mtime_ms, \
                         is_text, text_excerpt, recorded_at_ms \
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9) \
                     ON CONFLICT(exp_id, path_rel, change_kind) DO UPDATE SET \
                         size_bytes = excluded.size_bytes, \
                         sha256 = excluded.sha256, \
                         mtime_ms = excluded.mtime_ms, \
                         is_text = excluded.is_text, \
                         text_excerpt = excluded.text_excerpt, \
                         recorded_at_ms = excluded.recorded_at_ms;",
                )
                .map_err(|err| sqlite_err("prepare insert run artifact", err))?;

            for entry in &normalized {
                let size_bytes = u64_to_i64("run_artifacts.size_bytes", entry.size_bytes)?;
                stmt.execute(params![
                    exp_id.as_str(),
                    entry.path_rel.as_str(),
                    entry.change_kind.as_str(),
                    size_bytes,
                    entry.sha256.as_deref(),
                    entry.mtime_ms,
                    i64::from(entry.is_text),
                    entry.text_excerpt.as_deref(),
                    now_ms,
                ])
                .map_err(|err| sqlite_err("insert run artifact", err))?;
            }
        }
        tx.commit()
            .map_err(|err| sqlite_err("commit record_run_artifacts transaction", err))?;
        Ok(())
    }

    fn list_run_artifacts(
        &self,
        exp_id: &ExperimentId,
        limit: u32,
    ) -> Result<Vec<ArtifactEntry>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let limit_i64 = u32_to_i64(limit.min(MAX_ARTIFACT_QUERY_LIMIT));
        let sql = format!(
            "SELECT {ARTIFACT_ENTRY_COLUMNS} \
             FROM run_artifacts a \
             WHERE a.exp_id = ?1 \
             ORDER BY a.recorded_at_ms DESC, a.path_rel ASC, a.artifact_id DESC \
             LIMIT ?2;"
        );
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|err| sqlite_err("prepare list_run_artifacts", err))?;
        let mut rows = stmt
            .query(params![exp_id.as_str(), limit_i64])
            .map_err(|err| sqlite_err("query list_run_artifacts", err))?;
        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| sqlite_err("iterate list_run_artifacts", err))?
        {
            out.push(decode_artifact_entry(row, 0)?);
        }
        Ok(out)
    }

    fn search_run_artifacts_fts(
        &self,
        workspace_id: &WorkspaceId,
        query: &str,
        limit: u32,
    ) -> Result<Vec<ArtifactEntry>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let terms = extract_search_terms(query);
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let Some(escaped_query) = format_fts5_query(&terms) else {
            return Ok(Vec::new());
        };
        let limit_usize = i64_to_usize(
            "search_run_artifacts_fts.limit",
            u32_to_i64(limit.min(MAX_ARTIFACT_QUERY_LIMIT)),
        )?;

        let conn = self.lock_conn()?;
        let mut rows =
            query_run_artifacts_fts(&conn, workspace_id, &escaped_query, &terms, limit_usize)?;
        let fallback_rows = query_run_artifacts_fallback(&conn, workspace_id, &terms, limit_usize)?;
        let mut seen: HashSet<i64> = rows.iter().map(|row| row.artifact_id).collect();
        for row in fallback_rows {
            if seen.insert(row.artifact_id) {
                rows.push(row);
            }
        }
        rows.sort_by(|left, right| {
            right
                .recorded_at_ms
                .cmp(&left.recorded_at_ms)
                .then_with(|| left.entry.path_rel.cmp(&right.entry.path_rel))
                .then_with(|| right.artifact_id.cmp(&left.artifact_id))
        });
        rows.truncate(limit_usize);
        Ok(rows.into_iter().map(|row| row.entry).collect())
    }

    fn upsert_repro_bookmark(&self, bookmark: &ReproBookmark) -> Result<i64, CoreError> {
        bookmark.validate()?;
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| sqlite_err("begin upsert_repro_bookmark transaction", err))?;

        if let Some(exp_id) = bookmark.exp_id.as_ref() {
            let exp_workspace: Option<String> = tx
                .query_row(
                    "SELECT workspace_id FROM experiments WHERE exp_id = ?1;",
                    params![exp_id.as_str()],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| sqlite_err("query repro bookmark experiment workspace", err))?;
            if exp_workspace.as_deref() != Some(bookmark.workspace_id.as_str()) {
                return Err(CoreError::InvalidInput(format!(
                    "repro bookmark experiment {exp_id} does not belong to workspace {}",
                    bookmark.workspace_id
                )));
            }
        }

        let bookmark_id: i64 = tx
            .query_row(
                "INSERT INTO repro_bookmarks ( \
                     workspace_id, exp_id, kind, bookmark_key, note, payload_json, \
                     created_at_ms, updated_at_ms \
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8) \
                 ON CONFLICT(workspace_id, kind, bookmark_key) DO UPDATE SET \
                     exp_id = excluded.exp_id, \
                     note = excluded.note, \
                     payload_json = excluded.payload_json, \
                     updated_at_ms = excluded.updated_at_ms \
                 RETURNING bookmark_id;",
                params![
                    bookmark.workspace_id.as_str(),
                    bookmark.exp_id.as_ref().map(ExperimentId::as_str),
                    bookmark.kind.as_str(),
                    bookmark.bookmark_key.as_str(),
                    bookmark.note.as_deref(),
                    bookmark.payload_json.as_str(),
                    bookmark.created_at_ms,
                    bookmark.updated_at_ms,
                ],
                |row| row.get(0),
            )
            .map_err(|err| sqlite_err("upsert repro bookmark", err))?;

        tx.commit()
            .map_err(|err| sqlite_err("commit upsert_repro_bookmark transaction", err))?;
        Ok(bookmark_id)
    }

    fn list_repro_bookmarks(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<ReproBookmark>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let limit_i64 = u32_to_i64(limit.min(MAX_ARTIFACT_QUERY_LIMIT));
        let sql = format!(
            "SELECT {REPRO_BOOKMARK_COLUMNS} \
             FROM repro_bookmarks \
             WHERE workspace_id = ?1 \
             ORDER BY updated_at_ms DESC, bookmark_id DESC \
             LIMIT ?2;"
        );
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|err| sqlite_err("prepare list_repro_bookmarks", err))?;
        let mut rows = stmt
            .query(params![workspace_id.as_str(), limit_i64])
            .map_err(|err| sqlite_err("query list_repro_bookmarks", err))?;
        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| sqlite_err("iterate list_repro_bookmarks", err))?
        {
            out.push(decode_repro_bookmark(row)?);
        }
        Ok(out)
    }

    fn record_run_lineage(&self, lineage: &RunLineage) -> Result<(), CoreError> {
        lineage.validate()?;
        let hyperparams_json = serde_json::to_string(&lineage.hyperparams)
            .map_err(|err| json_err("serialize run_lineage.hyperparams", err))?;

        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| sqlite_err("begin record_run_lineage transaction", err))?;

        let exists: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM experiments WHERE exp_id = ?1;",
                params![lineage.exp_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| sqlite_err("query experiment existence for run_lineage", err))?;
        if exists.is_none() {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {}",
                lineage.exp_id
            )));
        }

        tx.execute(
            "INSERT INTO run_lineage ( \
                 exp_id, git_head, git_dirty, dirty_diff_sha256, diff_truncated, \
                 command_fingerprint, env_fingerprint, hyperparams_json, created_at_ms \
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9) \
             ON CONFLICT(exp_id) DO UPDATE SET \
                 git_head = excluded.git_head, \
                 git_dirty = excluded.git_dirty, \
                 dirty_diff_sha256 = excluded.dirty_diff_sha256, \
                 diff_truncated = excluded.diff_truncated, \
                 command_fingerprint = excluded.command_fingerprint, \
                 env_fingerprint = excluded.env_fingerprint, \
                 hyperparams_json = excluded.hyperparams_json, \
                 created_at_ms = excluded.created_at_ms;",
            params![
                lineage.exp_id.as_str(),
                lineage.git_head.as_deref(),
                i64::from(lineage.git_dirty),
                lineage.dirty_diff_sha256.as_deref(),
                i64::from(lineage.diff_truncated),
                lineage.command_fingerprint.as_str(),
                lineage.env_fingerprint.as_str(),
                hyperparams_json.as_str(),
                lineage.created_at_ms,
            ],
        )
        .map_err(|err| sqlite_err("upsert run_lineage", err))?;

        tx.commit()
            .map_err(|err| sqlite_err("commit record_run_lineage transaction", err))?;
        Ok(())
    }

    fn get_run_lineage(&self, exp_id: &ExperimentId) -> Result<Option<RunLineage>, CoreError> {
        let sql = format!(
            "SELECT {RUN_LINEAGE_COLUMNS} \
             FROM run_lineage \
             WHERE exp_id = ?1;"
        );
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|err| sqlite_err("prepare get_run_lineage", err))?;
        let mut rows = stmt
            .query(params![exp_id.as_str()])
            .map_err(|err| sqlite_err("query get_run_lineage", err))?;
        match rows
            .next()
            .map_err(|err| sqlite_err("fetch get_run_lineage", err))?
        {
            Some(row) => Ok(Some(decode_run_lineage(row)?)),
            None => Ok(None),
        }
    }

    fn list_queued_experiments(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<ExperimentRecord>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let sql = format!(
            "SELECT {EXPERIMENT_COLUMNS} \
             FROM experiments \
             WHERE workspace_id = ?1 AND status = 'queued' \
             ORDER BY created_at_ms ASC, exp_id ASC \
             LIMIT ?2;"
        );
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|err| sqlite_err("prepare list_queued_experiments", err))?;
        let mut rows = stmt
            .query(params![workspace_id.as_str(), u32_to_i64(limit)])
            .map_err(|err| sqlite_err("query list_queued_experiments", err))?;
        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| sqlite_err("iterate list_queued_experiments", err))?
        {
            out.push(decode_experiment_record(row)?);
        }
        Ok(out)
    }

    fn set_experiment_gpu_policy(
        &self,
        exp_id: &ExperimentId,
        policy: Option<&GpuPolicy>,
    ) -> Result<(), CoreError> {
        let serialized = match policy {
            Some(p) => {
                p.validate()?;
                Some(
                    serde_json::to_string(p)
                        .map_err(|err| json_err("serialize experiments.gpu_policy", err))?,
                )
            }
            None => None,
        };
        let conn = self.lock_conn()?;
        let updated = conn
            .execute(
                "UPDATE experiments SET gpu_policy = ?1 WHERE exp_id = ?2;",
                params![serialized.as_deref(), exp_id.as_str()],
            )
            .map_err(|err| sqlite_err("update experiment gpu_policy", err))?;
        if updated == 0 {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        }
        Ok(())
    }

    fn get_experiment_gpu_policy(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Option<GpuPolicy>, CoreError> {
        let conn = self.lock_conn()?;
        let row_value: Option<Option<String>> = conn
            .query_row(
                "SELECT gpu_policy FROM experiments WHERE exp_id = ?1;",
                params![exp_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| sqlite_err("query experiment gpu_policy", err))?;

        let Some(raw_policy) = row_value else {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        };

        match raw_policy {
            None => Ok(None),
            Some(raw) => {
                let parsed: GpuPolicy = serde_json::from_str(&raw)
                    .map_err(|err| json_err("deserialize experiments.gpu_policy", err))?;
                parsed
                    .validate()
                    .map_err(|err| corrupted_row("experiments.gpu_policy", err.to_string()))?;
                Ok(Some(parsed))
            }
        }
    }

    fn set_experiment_guard(
        &self,
        exp_id: &ExperimentId,
        guard: Option<&EarlyStopGuard>,
    ) -> Result<(), CoreError> {
        let serialized = match guard {
            Some(g) => {
                g.validate()?;
                Some(
                    serde_json::to_string(g)
                        .map_err(|err| json_err("serialize experiments.guard_json", err))?,
                )
            }
            None => None,
        };
        let conn = self.lock_conn()?;
        let updated = conn
            .execute(
                "UPDATE experiments SET guard_json = ?1 WHERE exp_id = ?2;",
                params![serialized.as_deref(), exp_id.as_str()],
            )
            .map_err(|err| sqlite_err("update experiment guard_json", err))?;
        if updated == 0 {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        }
        Ok(())
    }

    fn get_experiment_guard(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Option<EarlyStopGuard>, CoreError> {
        let conn = self.lock_conn()?;
        let row_value: Option<Option<String>> = conn
            .query_row(
                "SELECT guard_json FROM experiments WHERE exp_id = ?1;",
                params![exp_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| sqlite_err("query experiment guard_json", err))?;

        let Some(raw_guard) = row_value else {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        };

        match raw_guard {
            None => Ok(None),
            Some(raw) => {
                let parsed: EarlyStopGuard = serde_json::from_str(&raw)
                    .map_err(|err| json_err("deserialize experiments.guard_json", err))?;
                parsed
                    .validate()
                    .map_err(|err| corrupted_row("experiments.guard_json", err.to_string()))?;
                Ok(Some(parsed))
            }
        }
    }

    fn upsert_asset_cache(&self, record: &AssetCacheRecord) -> Result<(), CoreError> {
        if record.asset_id.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "asset_id must not be empty".to_owned(),
            ));
        }
        if record.source_url.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "source_url must not be empty".to_owned(),
            ));
        }
        if record.sha256.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "sha256 must not be empty".to_owned(),
            ));
        }
        if record.cache_path.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "cache_path must not be empty".to_owned(),
            ));
        }
        let size_bytes_i64 = i64::try_from(record.size_bytes).map_err(|_| {
            CoreError::InvalidInput(format!(
                "asset_cache.size_bytes exceeds SQLite i64 range: {}",
                record.size_bytes
            ))
        })?;

        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO asset_cache ( \
                 asset_id, source_url, sha256, size_bytes, cache_path, created_at_ms, last_used_at_ms \
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) \
             ON CONFLICT(asset_id) DO UPDATE SET \
                 source_url = excluded.source_url, \
                 sha256 = excluded.sha256, \
                 size_bytes = excluded.size_bytes, \
                 cache_path = excluded.cache_path, \
                 last_used_at_ms = excluded.last_used_at_ms;",
            params![
                record.asset_id.as_str(),
                record.source_url.as_str(),
                record.sha256.as_str(),
                size_bytes_i64,
                record.cache_path.as_str(),
                record.created_at_ms,
                record.last_used_at_ms,
            ],
        )
        .map_err(|err| sqlite_err("upsert asset_cache", err))?;
        Ok(())
    }

    fn get_asset_cache(&self, asset_id: &str) -> Result<Option<AssetCacheRecord>, CoreError> {
        let sql = format!("SELECT {ASSET_CACHE_COLUMNS} FROM asset_cache WHERE asset_id = ?1;");
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|err| sqlite_err("prepare get_asset_cache", err))?;
        let mut rows = stmt
            .query(params![asset_id])
            .map_err(|err| sqlite_err("query get_asset_cache", err))?;
        match rows
            .next()
            .map_err(|err| sqlite_err("fetch get_asset_cache", err))?
        {
            Some(row) => Ok(Some(decode_asset_cache_record(row)?)),
            None => Ok(None),
        }
    }

    fn replace_paper_doc_and_contents(
        &self,
        doc: &PaperDocRecord,
        chunks: &[PaperChunkRecord],
        claims: &[PaperClaimRecord],
    ) -> Result<(), CoreError> {
        validate_paper_doc_batch(doc, chunks, claims)?;
        let chunk_count_u32 = u32::try_from(chunks.len()).map_err(|_| {
            CoreError::InvalidInput("paper chunk count exceeds u32 range".to_owned())
        })?;
        let claim_count_u32 = u32::try_from(claims.len()).map_err(|_| {
            CoreError::InvalidInput("paper claim count exceeds u32 range".to_owned())
        })?;

        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| sqlite_err("begin replace_paper_doc_and_contents transaction", err))?;

        let ws_exists: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM workspaces WHERE workspace_id = ?1;",
                params![doc.workspace_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| sqlite_err("query workspace existence for paper_docs", err))?;
        if ws_exists.is_none() {
            return Err(CoreError::NotFound(format!(
                "workspace not found: {}",
                doc.workspace_id
            )));
        }

        let existing_workspace: Option<String> = tx
            .query_row(
                "SELECT workspace_id FROM paper_docs WHERE doc_id = ?1;",
                params![doc.doc_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| sqlite_err("query existing paper_doc workspace", err))?;
        if let Some(existing_ws) = existing_workspace
            && existing_ws != doc.workspace_id.as_str()
        {
            return Err(CoreError::InvalidInput(
                "paper doc belongs to another workspace".to_owned(),
            ));
        }

        tx.execute(
            "DELETE FROM paper_chunks WHERE doc_id = ?1;",
            params![doc.doc_id.as_str()],
        )
        .map_err(|err| sqlite_err("delete old paper_chunks", err))?;

        tx.execute(
            "DELETE FROM paper_claims WHERE doc_id = ?1;",
            params![doc.doc_id.as_str()],
        )
        .map_err(|err| sqlite_err("delete old paper_claims", err))?;

        tx.execute(
            "INSERT INTO paper_docs ( \
                 doc_id, workspace_id, source_kind, source_ref, title, source_sha256, \
                 chunk_count, claim_count, imported_at_ms \
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9) \
             ON CONFLICT(doc_id) DO UPDATE SET \
                 source_kind = excluded.source_kind, \
                 source_ref = excluded.source_ref, \
                 title = excluded.title, \
                 source_sha256 = excluded.source_sha256, \
                 chunk_count = excluded.chunk_count, \
                 claim_count = excluded.claim_count, \
                 imported_at_ms = excluded.imported_at_ms;",
            params![
                doc.doc_id.as_str(),
                doc.workspace_id.as_str(),
                doc.source_kind.as_str(),
                doc.source_ref.as_str(),
                doc.title.as_deref(),
                doc.source_sha256.as_str(),
                u32_to_i64(chunk_count_u32),
                u32_to_i64(claim_count_u32),
                doc.imported_at_ms,
            ],
        )
        .map_err(|err| sqlite_err("upsert paper_doc", err))?;

        {
            let mut chunk_stmt = tx
                .prepare(
                    "INSERT INTO paper_chunks ( \
                         chunk_id, doc_id, kind, ordinal, label, title, content, \
                         source_file, line_start \
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);",
                )
                .map_err(|err| sqlite_err("prepare insert paper_chunk", err))?;
            for chunk in chunks {
                chunk_stmt
                    .execute(params![
                        chunk.chunk_id.as_str(),
                        chunk.doc_id.as_str(),
                        chunk.kind.as_str(),
                        u32_to_i64(chunk.ordinal),
                        chunk.label.as_deref(),
                        chunk.title.as_str(),
                        chunk.content.as_str(),
                        chunk.source_file.as_deref(),
                        chunk.line_start.map(u32_to_i64),
                    ])
                    .map_err(|err| sqlite_err("insert paper_chunk", err))?;
            }
        }

        {
            let mut claim_stmt = tx
                .prepare(
                    "INSERT INTO paper_claims ( \
                         claim_id, doc_id, table_id, method_label, metric_name, goal, \
                         expected_value, tolerance, unit, dataset, status \
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11);",
                )
                .map_err(|err| sqlite_err("prepare insert paper_claim", err))?;
            for claim in claims {
                claim_stmt
                    .execute(params![
                        claim.claim_id.as_str(),
                        claim.doc_id.as_str(),
                        claim.table_id.as_str(),
                        claim.method_label.as_str(),
                        claim.metric_name.as_str(),
                        claim.goal.as_str(),
                        claim.expected_value,
                        claim.tolerance,
                        claim.unit.as_deref(),
                        claim.dataset.as_deref(),
                        claim.status.as_str(),
                    ])
                    .map_err(|err| sqlite_err("insert paper_claim", err))?;
            }
        }

        tx.commit()
            .map_err(|err| sqlite_err("commit replace_paper_doc_and_contents transaction", err))?;
        Ok(())
    }

    fn get_paper_doc(
        &self,
        workspace_id: &WorkspaceId,
        doc_id: &str,
    ) -> Result<Option<PaperDocRecord>, CoreError> {
        let sql = format!(
            "SELECT {PAPER_DOC_COLUMNS} \
             FROM paper_docs \
             WHERE doc_id = ?1 AND workspace_id = ?2;"
        );
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|err| sqlite_err("prepare get_paper_doc", err))?;
        let mut rows = stmt
            .query(params![doc_id, workspace_id.as_str()])
            .map_err(|err| sqlite_err("query get_paper_doc", err))?;
        match rows
            .next()
            .map_err(|err| sqlite_err("fetch get_paper_doc", err))?
        {
            Some(row) => Ok(Some(decode_paper_doc_record(row)?)),
            None => Ok(None),
        }
    }

    fn list_paper_docs(
        &self,
        workspace_id: &WorkspaceId,
    ) -> Result<Vec<PaperDocRecord>, CoreError> {
        let sql = format!(
            "SELECT {PAPER_DOC_COLUMNS} \
             FROM paper_docs \
             WHERE workspace_id = ?1 \
             ORDER BY imported_at_ms DESC, doc_id ASC;"
        );
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|err| sqlite_err("prepare list_paper_docs", err))?;
        let mut rows = stmt
            .query(params![workspace_id.as_str()])
            .map_err(|err| sqlite_err("query list_paper_docs", err))?;
        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| sqlite_err("iterate list_paper_docs", err))?
        {
            out.push(decode_paper_doc_record(row)?);
        }
        Ok(out)
    }

    fn list_paper_chunks(
        &self,
        doc_id: &str,
        kind: Option<PaperChunkKind>,
        limit: usize,
    ) -> Result<Vec<PaperChunkRecord>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let limit_i64 = usize_limit_to_i64(limit);
        let kind_str = kind.map(PaperChunkKind::as_str);
        let sql = format!(
            "SELECT {PAPER_CHUNK_COLUMNS} \
             FROM paper_chunks \
             WHERE doc_id = ?1 \
               AND (?2 IS NULL OR kind = ?2) \
             ORDER BY ordinal ASC, chunk_id ASC \
             LIMIT ?3;"
        );
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|err| sqlite_err("prepare list_paper_chunks", err))?;
        let mut rows = stmt
            .query(params![doc_id, kind_str, limit_i64])
            .map_err(|err| sqlite_err("query list_paper_chunks", err))?;
        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| sqlite_err("iterate list_paper_chunks", err))?
        {
            out.push(decode_paper_chunk_record(row)?);
        }
        Ok(out)
    }

    fn search_paper_chunks_fts(
        &self,
        doc_id: &str,
        query: &str,
        limit: usize,
    ) -> Result<Vec<PaperChunkRecord>, CoreError> {
        if limit == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let terms = extract_search_terms(query);
        let escaped_query = format_fts5_query(&terms);
        let fallback_terms = if terms.is_empty() {
            extract_symbol_fallback_terms(query)
        } else {
            terms.clone()
        };
        if fallback_terms.is_empty() {
            return Ok(Vec::new());
        }

        let conn = self.lock_conn()?;
        let mut results = Vec::new();
        let mut seen_ids = HashSet::new();

        if let Some(escaped) = escaped_query.as_deref()
            && let Ok(fts_hits) = query_paper_chunks_fts(&conn, doc_id, escaped, &terms, limit)
        {
            for chunk in fts_hits {
                if seen_ids.insert(chunk.chunk_id.clone()) {
                    results.push(chunk);
                    if results.len() >= limit {
                        return Ok(results);
                    }
                }
            }
        }

        let remaining = limit.saturating_sub(results.len());
        if remaining > 0 {
            let fallback_hits =
                query_paper_chunks_fallback(&conn, doc_id, &fallback_terms, &seen_ids, remaining)?;
            for chunk in fallback_hits {
                if seen_ids.insert(chunk.chunk_id.clone()) {
                    results.push(chunk);
                    if results.len() >= limit {
                        break;
                    }
                }
            }
        }
        Ok(results)
    }

    fn list_paper_claims(
        &self,
        doc_id: &str,
        limit: usize,
    ) -> Result<Vec<PaperClaimRecord>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let limit_i64 = usize_limit_to_i64(limit);
        let sql = format!(
            "SELECT {PAPER_CLAIM_COLUMNS} \
             FROM paper_claims \
             WHERE doc_id = ?1 \
             ORDER BY table_id ASC, method_label ASC, metric_name ASC, claim_id ASC \
             LIMIT ?2;"
        );
        let conn = self.lock_conn()?;
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|err| sqlite_err("prepare list_paper_claims", err))?;
        let mut rows = stmt
            .query(params![doc_id, limit_i64])
            .map_err(|err| sqlite_err("query list_paper_claims", err))?;
        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|err| sqlite_err("iterate list_paper_claims", err))?
        {
            out.push(decode_paper_claim_record(row)?);
        }
        Ok(out)
    }

    fn update_paper_claim_status(
        &self,
        claim_id: &str,
        status: PaperClaimStatus,
    ) -> Result<(), CoreError> {
        let conn = self.lock_conn()?;
        let updated = conn
            .execute(
                "UPDATE paper_claims SET status = ?1 WHERE claim_id = ?2;",
                params![status.as_str(), claim_id],
            )
            .map_err(|err| sqlite_err("update paper claim status", err))?;
        if updated == 0 {
            return Err(CoreError::NotFound(format!(
                "paper claim not found: {claim_id}"
            )));
        }
        Ok(())
    }
}

fn usize_limit_to_i64(limit: usize) -> i64 {
    i64::try_from(limit).unwrap_or(i64::MAX)
}

fn validate_paper_doc_batch(
    doc: &PaperDocRecord,
    chunks: &[PaperChunkRecord],
    claims: &[PaperClaimRecord],
) -> Result<(), CoreError> {
    if doc.doc_id.trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "paper doc_id must not be empty".to_owned(),
        ));
    }
    if doc.source_ref.trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "paper source_ref must not be empty".to_owned(),
        ));
    }
    if doc.source_sha256.trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "paper source_sha256 must not be empty".to_owned(),
        ));
    }
    for chunk in chunks {
        if chunk.doc_id != doc.doc_id {
            return Err(CoreError::InvalidInput(format!(
                "paper chunk '{}' doc_id '{}' does not match doc '{}'",
                chunk.chunk_id, chunk.doc_id, doc.doc_id
            )));
        }
        if chunk.chunk_id.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "paper chunk_id must not be empty".to_owned(),
            ));
        }
    }
    for claim in claims {
        if claim.doc_id != doc.doc_id {
            return Err(CoreError::InvalidInput(format!(
                "paper claim '{}' doc_id '{}' does not match doc '{}'",
                claim.claim_id, claim.doc_id, doc.doc_id
            )));
        }
        if claim.claim_id.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "paper claim_id must not be empty".to_owned(),
            ));
        }
        if claim.table_id.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "paper claim table_id must not be empty".to_owned(),
            ));
        }
        if claim.method_label.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "paper claim method_label must not be empty".to_owned(),
            ));
        }
        if claim.metric_name.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "paper claim metric_name must not be empty".to_owned(),
            ));
        }
        if !claim.expected_value.is_finite() {
            return Err(CoreError::InvalidInput(format!(
                "paper claim '{}' expected_value must be finite",
                claim.claim_id
            )));
        }
        if !claim.tolerance.is_none_or(|t| t.is_finite() && t >= 0.0) {
            return Err(CoreError::InvalidInput(format!(
                "paper claim '{}' tolerance must be finite and non-negative",
                claim.claim_id
            )));
        }
    }
    Ok(())
}

fn extract_symbol_fallback_terms(query: &str) -> Vec<String> {
    let sanitized: String = query.chars().filter(|&ch| ch != '\0').collect();
    let mut terms = Vec::new();
    for raw in sanitized.split_whitespace() {
        let unquoted = raw.trim_matches('"');
        if !unquoted.is_empty() && !terms.iter().any(|existing| existing == unquoted) {
            terms.push(unquoted.to_owned());
        }
    }
    terms
}

fn query_paper_chunks_fts(
    conn: &Connection,
    doc_id: &str,
    escaped_query: &str,
    terms: &[String],
    limit: usize,
) -> Result<Vec<PaperChunkRecord>, CoreError> {
    let sql = format!(
        "SELECT {PAPER_CHUNK_JOIN_COLUMNS} \
         FROM paper_chunks_fts \
         INNER JOIN paper_chunks pc ON pc.row_id = paper_chunks_fts.rowid \
         WHERE paper_chunks_fts MATCH ?1 AND pc.doc_id = ?2 \
         ORDER BY bm25(paper_chunks_fts), pc.ordinal ASC, pc.chunk_id ASC;"
    );
    let mut stmt = conn
        .prepare(&sql)
        .map_err(|err| sqlite_err("prepare query_paper_chunks_fts", err))?;
    let mut rows = stmt
        .query(params![escaped_query, doc_id])
        .map_err(|err| sqlite_err("query query_paper_chunks_fts", err))?;
    let mut out = Vec::new();
    while let Some(row) = rows
        .next()
        .map_err(|err| sqlite_err("iterate query_paper_chunks_fts", err))?
    {
        let candidate = decode_paper_chunk_record(row)?;
        if paper_chunk_matches_terms(&candidate.title, &candidate.content, terms) {
            out.push(candidate);
            if out.len() >= limit {
                break;
            }
        }
    }
    Ok(out)
}

fn query_paper_chunks_fallback(
    conn: &Connection,
    doc_id: &str,
    terms: &[String],
    seen_ids: &HashSet<String>,
    limit: usize,
) -> Result<Vec<PaperChunkRecord>, CoreError> {
    let partitioned = partition_search_terms(terms);
    let sql_ascii_count = partitioned
        .ascii_lower
        .len()
        .min(MAX_SQL_ASCII_TERM_PREDICATES);
    let mut bound_values = vec![Value::Text(doc_id.to_owned())];
    let mut sql = format!(
        "SELECT {PAPER_CHUNK_COLUMNS} \
         FROM paper_chunks \
         WHERE doc_id = ?1"
    );
    for term in &partitioned.ascii_lower[..sql_ascii_count] {
        let idx = bound_values.len() + 1;
        sql.push_str(&format!(
            " AND (instr(lower(title), lower(?{idx})) > 0 OR instr(lower(content), lower(?{idx})) > 0)"
        ));
        bound_values.push(Value::Text(term.clone()));
    }
    sql.push_str(" ORDER BY ordinal ASC, chunk_id ASC;");

    let mut stmt = conn
        .prepare(&sql)
        .map_err(|err| sqlite_err("prepare query_paper_chunks_fallback", err))?;
    let mut rows = stmt
        .query(params_from_iter(bound_values.iter()))
        .map_err(|err| sqlite_err("query query_paper_chunks_fallback", err))?;
    let mut out = Vec::new();
    while let Some(row) = rows
        .next()
        .map_err(|err| sqlite_err("iterate query_paper_chunks_fallback", err))?
    {
        let candidate = decode_paper_chunk_record(row)?;
        if seen_ids.contains(&candidate.chunk_id) {
            continue;
        }
        if paper_chunk_matches_terms(&candidate.title, &candidate.content, terms) {
            out.push(candidate);
            if out.len() >= limit {
                break;
            }
        }
    }
    Ok(out)
}

fn paper_chunk_matches_terms(title: &str, content: &str, terms: &[String]) -> bool {
    if terms.is_empty() {
        return false;
    }
    let has_unicode = terms.iter().any(|term| !term.is_ascii());
    let (title_lower, content_lower) = if has_unicode {
        (Some(title.to_lowercase()), Some(content.to_lowercase()))
    } else {
        (None, None)
    };
    for term in terms {
        if term.is_ascii() {
            if !contains_ignore_ascii_case(title, term)
                && !contains_ignore_ascii_case(content, term)
            {
                return false;
            }
        } else {
            let lowered = term.to_lowercase();
            let in_title = title_lower
                .as_deref()
                .is_some_and(|hay| hay.contains(&lowered));
            let in_content = content_lower
                .as_deref()
                .is_some_and(|hay| hay.contains(&lowered));
            if !in_title && !in_content {
                return false;
            }
        }
    }
    true
}

fn decode_asset_cache_record(row: &Row<'_>) -> Result<AssetCacheRecord, CoreError> {
    let asset_id: String = row
        .get(0)
        .map_err(|err| sqlite_err("decode asset_cache.asset_id", err))?;
    let source_url: String = row
        .get(1)
        .map_err(|err| sqlite_err("decode asset_cache.source_url", err))?;
    let sha256: String = row
        .get(2)
        .map_err(|err| sqlite_err("decode asset_cache.sha256", err))?;
    let size_bytes_raw: i64 = row
        .get(3)
        .map_err(|err| sqlite_err("decode asset_cache.size_bytes", err))?;
    let cache_path: String = row
        .get(4)
        .map_err(|err| sqlite_err("decode asset_cache.cache_path", err))?;
    let created_at_ms: i64 = row
        .get(5)
        .map_err(|err| sqlite_err("decode asset_cache.created_at_ms", err))?;
    let last_used_at_ms: i64 = row
        .get(6)
        .map_err(|err| sqlite_err("decode asset_cache.last_used_at_ms", err))?;
    let size_bytes = i64_to_u64("asset_cache.size_bytes", size_bytes_raw)?;
    Ok(AssetCacheRecord {
        asset_id,
        source_url,
        sha256,
        size_bytes,
        cache_path,
        created_at_ms,
        last_used_at_ms,
    })
}

fn decode_paper_doc_record(row: &Row<'_>) -> Result<PaperDocRecord, CoreError> {
    let doc_id: String = row
        .get(0)
        .map_err(|err| sqlite_err("decode paper_docs.doc_id", err))?;
    let workspace_id_raw: String = row
        .get(1)
        .map_err(|err| sqlite_err("decode paper_docs.workspace_id", err))?;
    let source_kind_raw: String = row
        .get(2)
        .map_err(|err| sqlite_err("decode paper_docs.source_kind", err))?;
    let source_ref: String = row
        .get(3)
        .map_err(|err| sqlite_err("decode paper_docs.source_ref", err))?;
    let title: Option<String> = row
        .get(4)
        .map_err(|err| sqlite_err("decode paper_docs.title", err))?;
    let source_sha256: String = row
        .get(5)
        .map_err(|err| sqlite_err("decode paper_docs.source_sha256", err))?;
    let chunk_count_raw: i64 = row
        .get(6)
        .map_err(|err| sqlite_err("decode paper_docs.chunk_count", err))?;
    let claim_count_raw: i64 = row
        .get(7)
        .map_err(|err| sqlite_err("decode paper_docs.claim_count", err))?;
    let imported_at_ms: i64 = row
        .get(8)
        .map_err(|err| sqlite_err("decode paper_docs.imported_at_ms", err))?;

    let workspace_id = WorkspaceId::new(workspace_id_raw)
        .map_err(|err| corrupted_row("paper_docs.workspace_id", err.to_string()))?;
    let source_kind = PaperSourceKind::from_str(&source_kind_raw)
        .map_err(|err| corrupted_row("paper_docs.source_kind", err.to_string()))?;
    let chunk_count = i64_to_u32("paper_docs.chunk_count", chunk_count_raw)?;
    let claim_count = i64_to_u32("paper_docs.claim_count", claim_count_raw)?;

    Ok(PaperDocRecord {
        doc_id,
        workspace_id,
        source_kind,
        source_ref,
        title,
        source_sha256,
        chunk_count,
        claim_count,
        imported_at_ms,
    })
}

fn decode_paper_chunk_record(row: &Row<'_>) -> Result<PaperChunkRecord, CoreError> {
    let chunk_id: String = row
        .get(0)
        .map_err(|err| sqlite_err("decode paper_chunks.chunk_id", err))?;
    let doc_id: String = row
        .get(1)
        .map_err(|err| sqlite_err("decode paper_chunks.doc_id", err))?;
    let kind_raw: String = row
        .get(2)
        .map_err(|err| sqlite_err("decode paper_chunks.kind", err))?;
    let ordinal_raw: i64 = row
        .get(3)
        .map_err(|err| sqlite_err("decode paper_chunks.ordinal", err))?;
    let label: Option<String> = row
        .get(4)
        .map_err(|err| sqlite_err("decode paper_chunks.label", err))?;
    let title: String = row
        .get(5)
        .map_err(|err| sqlite_err("decode paper_chunks.title", err))?;
    let content: String = row
        .get(6)
        .map_err(|err| sqlite_err("decode paper_chunks.content", err))?;
    let source_file: Option<String> = row
        .get(7)
        .map_err(|err| sqlite_err("decode paper_chunks.source_file", err))?;
    let line_start_raw: Option<i64> = row
        .get(8)
        .map_err(|err| sqlite_err("decode paper_chunks.line_start", err))?;

    let kind = PaperChunkKind::from_str(&kind_raw)
        .map_err(|err| corrupted_row("paper_chunks.kind", err.to_string()))?;
    let ordinal = i64_to_u32("paper_chunks.ordinal", ordinal_raw)?;
    let line_start = match line_start_raw {
        Some(v) => Some(i64_to_u32("paper_chunks.line_start", v)?),
        None => None,
    };

    Ok(PaperChunkRecord {
        chunk_id,
        doc_id,
        kind,
        ordinal,
        label,
        title,
        content,
        source_file,
        line_start,
    })
}

fn decode_paper_claim_record(row: &Row<'_>) -> Result<PaperClaimRecord, CoreError> {
    let claim_id: String = row
        .get(0)
        .map_err(|err| sqlite_err("decode paper_claims.claim_id", err))?;
    let doc_id: String = row
        .get(1)
        .map_err(|err| sqlite_err("decode paper_claims.doc_id", err))?;
    let table_id: String = row
        .get(2)
        .map_err(|err| sqlite_err("decode paper_claims.table_id", err))?;
    let method_label: String = row
        .get(3)
        .map_err(|err| sqlite_err("decode paper_claims.method_label", err))?;
    let metric_name: String = row
        .get(4)
        .map_err(|err| sqlite_err("decode paper_claims.metric_name", err))?;
    let goal_raw: String = row
        .get(5)
        .map_err(|err| sqlite_err("decode paper_claims.goal", err))?;
    let expected_value: f64 = row
        .get(6)
        .map_err(|err| sqlite_err("decode paper_claims.expected_value", err))?;
    let tolerance: Option<f64> = row
        .get(7)
        .map_err(|err| sqlite_err("decode paper_claims.tolerance", err))?;
    let unit: Option<String> = row
        .get(8)
        .map_err(|err| sqlite_err("decode paper_claims.unit", err))?;
    let dataset: Option<String> = row
        .get(9)
        .map_err(|err| sqlite_err("decode paper_claims.dataset", err))?;
    let status_raw: String = row
        .get(10)
        .map_err(|err| sqlite_err("decode paper_claims.status", err))?;

    let goal = GuardGoal::from_str(&goal_raw)
        .map_err(|err| corrupted_row("paper_claims.goal", err.to_string()))?;
    let status = PaperClaimStatus::from_str(&status_raw)
        .map_err(|err| corrupted_row("paper_claims.status", err.to_string()))?;
    if !expected_value.is_finite() {
        return Err(corrupted_row(
            "paper_claims.expected_value",
            "expected_value must be finite",
        ));
    }
    if !tolerance.is_none_or(|t| t.is_finite() && t >= 0.0) {
        return Err(corrupted_row(
            "paper_claims.tolerance",
            "tolerance must be finite and non-negative",
        ));
    }

    Ok(PaperClaimRecord {
        claim_id,
        doc_id,
        table_id,
        method_label,
        metric_name,
        goal,
        expected_value,
        tolerance,
        unit,
        dataset,
        status,
    })
}

struct ArtifactSearchRow {
    artifact_id: i64,
    recorded_at_ms: i64,
    entry: ArtifactEntry,
}

fn query_run_artifacts_fts(
    conn: &Connection,
    workspace_id: &WorkspaceId,
    escaped_query: &str,
    terms: &[String],
    limit: usize,
) -> Result<Vec<ArtifactSearchRow>, CoreError> {
    let sql = format!(
        "SELECT a.artifact_id, a.recorded_at_ms, {ARTIFACT_ENTRY_COLUMNS} \
         FROM run_artifacts_fts \
         INNER JOIN run_artifacts a ON a.artifact_id = run_artifacts_fts.rowid \
         INNER JOIN experiments e ON e.exp_id = a.exp_id \
         WHERE run_artifacts_fts MATCH ?1 AND e.workspace_id = ?2 \
         ORDER BY a.recorded_at_ms DESC, a.path_rel ASC, a.artifact_id DESC;"
    );
    let mut stmt = conn
        .prepare(&sql)
        .map_err(|err| sqlite_err("prepare query_run_artifacts_fts", err))?;
    let mut rows = stmt
        .query(params![escaped_query, workspace_id.as_str()])
        .map_err(|err| sqlite_err("query query_run_artifacts_fts", err))?;
    let mut out = Vec::new();
    while let Some(row) = rows
        .next()
        .map_err(|err| sqlite_err("iterate query_run_artifacts_fts", err))?
    {
        let candidate = decode_artifact_search_row(row)?;
        if artifact_matches_terms(
            candidate.entry.text_excerpt.as_deref(),
            candidate.entry.path_rel.as_str(),
            terms,
        ) {
            out.push(candidate);
            if out.len() >= limit {
                break;
            }
        }
    }
    Ok(out)
}

fn query_run_artifacts_fallback(
    conn: &Connection,
    workspace_id: &WorkspaceId,
    terms: &[String],
    limit: usize,
) -> Result<Vec<ArtifactSearchRow>, CoreError> {
    let partitioned = partition_search_terms(terms);
    let sql_ascii_count = partitioned
        .ascii_lower
        .len()
        .min(MAX_SQL_ASCII_TERM_PREDICATES);
    let mut bound_values = vec![Value::Text(workspace_id.as_str().to_owned())];
    let mut sql = format!(
        "SELECT a.artifact_id, a.recorded_at_ms, {ARTIFACT_ENTRY_COLUMNS} \
         FROM run_artifacts a \
         INNER JOIN experiments e ON e.exp_id = a.exp_id \
         WHERE e.workspace_id = ?1"
    );
    for term in &partitioned.ascii_lower[..sql_ascii_count] {
        let idx = bound_values.len() + 1;
        sql.push_str(&format!(
            " AND (instr(lower(COALESCE(a.text_excerpt, '')), lower(?{idx})) > 0 OR instr(lower(a.path_rel), lower(?{idx})) > 0)"
        ));
        bound_values.push(Value::Text(term.clone()));
    }
    sql.push_str(" ORDER BY a.recorded_at_ms DESC, a.path_rel ASC, a.artifact_id DESC;");

    let mut stmt = conn
        .prepare(&sql)
        .map_err(|err| sqlite_err("prepare query_run_artifacts_fallback", err))?;
    let mut rows = stmt
        .query(params_from_iter(bound_values.iter()))
        .map_err(|err| sqlite_err("query query_run_artifacts_fallback", err))?;
    let mut out = Vec::new();
    while let Some(row) = rows
        .next()
        .map_err(|err| sqlite_err("iterate query_run_artifacts_fallback", err))?
    {
        let candidate = decode_artifact_search_row(row)?;
        if artifact_matches_terms(
            candidate.entry.text_excerpt.as_deref(),
            candidate.entry.path_rel.as_str(),
            terms,
        ) {
            out.push(candidate);
            if out.len() >= limit {
                break;
            }
        }
    }
    Ok(out)
}

fn artifact_matches_terms(text_excerpt: Option<&str>, path_rel: &str, terms: &[String]) -> bool {
    if terms.is_empty() {
        return false;
    }
    let text = text_excerpt.unwrap_or("");
    let text_lower = text.to_lowercase();
    let path_lower = path_rel.to_lowercase();
    for term in terms {
        if term.is_ascii() {
            if !contains_ignore_ascii_case(text, term)
                && !contains_ignore_ascii_case(path_rel, term)
            {
                return false;
            }
        } else {
            let lowered = term.to_lowercase();
            if !text_lower.contains(&lowered) && !path_lower.contains(&lowered) {
                return false;
            }
        }
    }
    true
}

fn decode_artifact_search_row(row: &Row<'_>) -> Result<ArtifactSearchRow, CoreError> {
    let artifact_id: i64 = row
        .get(0)
        .map_err(|err| sqlite_err("decode run_artifacts.artifact_id", err))?;
    let recorded_at_ms: i64 = row
        .get(1)
        .map_err(|err| sqlite_err("decode run_artifacts.recorded_at_ms", err))?;
    let entry = decode_artifact_entry(row, 2)?;
    Ok(ArtifactSearchRow {
        artifact_id,
        recorded_at_ms,
        entry,
    })
}

fn decode_artifact_entry(row: &Row<'_>, offset: usize) -> Result<ArtifactEntry, CoreError> {
    let path_rel: String = row
        .get(offset)
        .map_err(|err| sqlite_err("decode run_artifacts.path_rel", err))?;
    let change_kind_raw: String = row
        .get(offset + 1)
        .map_err(|err| sqlite_err("decode run_artifacts.change_kind", err))?;
    let size_bytes_raw: i64 = row
        .get(offset + 2)
        .map_err(|err| sqlite_err("decode run_artifacts.size_bytes", err))?;
    let sha256: Option<String> = row
        .get(offset + 3)
        .map_err(|err| sqlite_err("decode run_artifacts.sha256", err))?;
    let mtime_ms: Option<i64> = row
        .get(offset + 4)
        .map_err(|err| sqlite_err("decode run_artifacts.mtime_ms", err))?;
    let is_text_raw: i64 = row
        .get(offset + 5)
        .map_err(|err| sqlite_err("decode run_artifacts.is_text", err))?;
    let text_excerpt: Option<String> = row
        .get(offset + 6)
        .map_err(|err| sqlite_err("decode run_artifacts.text_excerpt", err))?;

    let change_kind = ArtifactChangeKind::from_str(&change_kind_raw)
        .map_err(|err| corrupted_row("run_artifacts.change_kind", err.to_string()))?;
    let size_bytes = i64_to_u64("run_artifacts.size_bytes", size_bytes_raw)?;
    Ok(ArtifactEntry {
        path_rel,
        change_kind,
        size_bytes,
        sha256,
        mtime_ms,
        is_text: is_text_raw != 0,
        text_excerpt,
    })
}

fn decode_repro_bookmark(row: &Row<'_>) -> Result<ReproBookmark, CoreError> {
    let workspace_id_raw: String = row
        .get(0)
        .map_err(|err| sqlite_err("decode repro_bookmarks.workspace_id", err))?;
    let exp_id_raw: Option<String> = row
        .get(1)
        .map_err(|err| sqlite_err("decode repro_bookmarks.exp_id", err))?;
    let kind_raw: String = row
        .get(2)
        .map_err(|err| sqlite_err("decode repro_bookmarks.kind", err))?;
    let bookmark_key: String = row
        .get(3)
        .map_err(|err| sqlite_err("decode repro_bookmarks.bookmark_key", err))?;
    let note: Option<String> = row
        .get(4)
        .map_err(|err| sqlite_err("decode repro_bookmarks.note", err))?;
    let payload_json: String = row
        .get(5)
        .map_err(|err| sqlite_err("decode repro_bookmarks.payload_json", err))?;
    let created_at_ms: i64 = row
        .get(6)
        .map_err(|err| sqlite_err("decode repro_bookmarks.created_at_ms", err))?;
    let updated_at_ms: i64 = row
        .get(7)
        .map_err(|err| sqlite_err("decode repro_bookmarks.updated_at_ms", err))?;

    let workspace_id = WorkspaceId::new(workspace_id_raw)
        .map_err(|err| corrupted_row("repro_bookmarks.workspace_id", err.to_string()))?;
    let exp_id = match exp_id_raw {
        Some(raw) => Some(
            ExperimentId::new(raw)
                .map_err(|err| corrupted_row("repro_bookmarks.exp_id", err.to_string()))?,
        ),
        None => None,
    };
    let kind = ReproBookmarkKind::from_str(&kind_raw)
        .map_err(|err| corrupted_row("repro_bookmarks.kind", err.to_string()))?;

    Ok(ReproBookmark {
        workspace_id,
        exp_id,
        kind,
        bookmark_key,
        note,
        payload_json,
        created_at_ms,
        updated_at_ms,
    })
}

fn decode_run_lineage(row: &Row<'_>) -> Result<RunLineage, CoreError> {
    let exp_id_raw: String = row
        .get(0)
        .map_err(|err| sqlite_err("decode run_lineage.exp_id", err))?;
    let git_head: Option<String> = row
        .get(1)
        .map_err(|err| sqlite_err("decode run_lineage.git_head", err))?;
    let git_dirty_raw: i64 = row
        .get(2)
        .map_err(|err| sqlite_err("decode run_lineage.git_dirty", err))?;
    let dirty_diff_sha256: Option<String> = row
        .get(3)
        .map_err(|err| sqlite_err("decode run_lineage.dirty_diff_sha256", err))?;
    let diff_truncated_raw: i64 = row
        .get(4)
        .map_err(|err| sqlite_err("decode run_lineage.diff_truncated", err))?;
    let command_fingerprint: String = row
        .get(5)
        .map_err(|err| sqlite_err("decode run_lineage.command_fingerprint", err))?;
    let env_fingerprint: String = row
        .get(6)
        .map_err(|err| sqlite_err("decode run_lineage.env_fingerprint", err))?;
    let hyperparams_json: String = row
        .get(7)
        .map_err(|err| sqlite_err("decode run_lineage.hyperparams_json", err))?;
    let created_at_ms: i64 = row
        .get(8)
        .map_err(|err| sqlite_err("decode run_lineage.created_at_ms", err))?;

    let exp_id = ExperimentId::new(exp_id_raw)
        .map_err(|err| corrupted_row("run_lineage.exp_id", err.to_string()))?;
    let hyperparams: BTreeMap<String, String> = serde_json::from_str(&hyperparams_json)
        .map_err(|err| json_err("deserialize run_lineage.hyperparams_json", err))?;

    Ok(RunLineage {
        exp_id,
        git_head,
        git_dirty: git_dirty_raw != 0,
        dirty_diff_sha256,
        diff_truncated: diff_truncated_raw != 0,
        command_fingerprint,
        env_fingerprint,
        hyperparams,
        created_at_ms,
    })
}

struct MetricsSqlPlan {
    sql: String,
    bound_values: Vec<Value>,
}

fn expand_metric_query_names(names: &[String]) -> Vec<String> {
    let mut expanded_names = Vec::with_capacity(names.len());
    for name in names {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !expanded_names.iter().any(|existing| existing == trimmed) {
            expanded_names.push(trimmed.to_owned());
        }
        let lowered = trimmed.to_ascii_lowercase();
        if lowered != trimmed && !expanded_names.contains(&lowered) {
            expanded_names.push(lowered);
        }
    }
    expanded_names
}

fn bind_expanded_names(names: &[String], bound_values: &mut Vec<Value>) -> String {
    let mut placeholders = Vec::with_capacity(names.len());
    for name in names {
        let idx = bound_values.len() + 1;
        placeholders.push(format!("?{idx}"));
        bound_values.push(Value::Text(name.clone()));
    }
    placeholders.join(", ")
}

fn build_metrics_sql_plan_with_expanded(
    exp_id: &ExperimentId,
    expanded_names: Option<&[String]>,
    limit: u32,
) -> MetricsSqlPlan {
    let mut bound_values = Vec::new();
    bound_values.push(Value::Text(exp_id.as_str().to_owned()));

    let sql = match expanded_names {
        None => {
            bound_values.push(Value::Integer(u32_to_i64(limit)));
            "SELECT metric_id, exp_id, name, step, epoch, value_f64, special_value, \
                    unit, is_anomaly, source_seq, recorded_at_ms \
             FROM metrics \
             WHERE exp_id = ?1 \
             ORDER BY metric_id DESC \
             LIMIT ?2;"
                .to_owned()
        }
        Some(names) => {
            let in_clause = bind_expanded_names(names, &mut bound_values);
            let limit_placeholder = bound_values.len() + 1;
            bound_values.push(Value::Integer(u32_to_i64(limit)));
            format!(
                "SELECT metric_id, exp_id, name, step, epoch, value_f64, special_value, \
                        unit, is_anomaly, source_seq, recorded_at_ms \
                 FROM metrics \
                 WHERE exp_id = ?1 AND name IN ({in_clause}) \
                 ORDER BY metric_id DESC \
                 LIMIT ?{limit_placeholder};"
            )
        }
    };

    MetricsSqlPlan { sql, bound_values }
}

#[cfg(test)]
fn build_metrics_sql_plan(query: &MetricQuery) -> MetricsSqlPlan {
    let expanded_names = query.names.as_deref().map(expand_metric_query_names);
    build_metrics_sql_plan_with_expanded(&query.exp_id, expanded_names.as_deref(), query.limit)
}

fn build_latest_series_and_anomalies_sql_plan(
    exp_id: &ExperimentId,
    expanded_names: Option<&[String]>,
) -> MetricsSqlPlan {
    let mut bound_values = Vec::new();
    bound_values.push(Value::Text(exp_id.as_str().to_owned()));

    let sql = match expanded_names {
        None => LATEST_SERIES_AND_ANOMALIES_SQL.to_owned(),
        Some(names) => {
            let in_clause = bind_expanded_names(names, &mut bound_values);
            format!(
                "SELECT m.metric_id, m.exp_id, m.name, m.step, m.epoch, m.value_f64, m.special_value, \
                        m.unit, m.is_anomaly, m.source_seq, m.recorded_at_ms \
                 FROM metrics m \
                 INNER JOIN ( \
                     SELECT MAX(metric_id) AS keep_id \
                     FROM metrics \
                     WHERE exp_id = ?1 AND name IN ({in_clause}) \
                     GROUP BY name \
                     UNION \
                     SELECT MAX(metric_id) AS keep_id \
                     FROM metrics \
                     WHERE exp_id = ?1 AND name IN ({in_clause}) AND is_anomaly = 1 \
                     GROUP BY name \
                 ) k ON m.metric_id = k.keep_id \
                 ORDER BY m.metric_id DESC;"
            )
        }
    };

    MetricsSqlPlan { sql, bound_values }
}

fn build_earliest_series_sql_plan(
    exp_id: &ExperimentId,
    expanded_names: Option<&[String]>,
) -> MetricsSqlPlan {
    let mut bound_values = Vec::new();
    bound_values.push(Value::Text(exp_id.as_str().to_owned()));

    let sql = match expanded_names {
        None => EARLIEST_SERIES_SQL.to_owned(),
        Some(names) => {
            let in_clause = bind_expanded_names(names, &mut bound_values);
            format!(
                "SELECT m.metric_id, m.exp_id, m.name, m.step, m.epoch, m.value_f64, m.special_value, \
                        m.unit, m.is_anomaly, m.source_seq, m.recorded_at_ms \
                 FROM metrics m \
                 INNER JOIN ( \
                     SELECT MIN(metric_id) AS keep_id \
                     FROM metrics \
                     WHERE exp_id = ?1 AND name IN ({in_clause}) \
                     GROUP BY name \
                 ) k ON m.metric_id = k.keep_id \
                 ORDER BY m.metric_id ASC;"
            )
        }
    };

    MetricsSqlPlan { sql, bound_values }
}

fn execute_metrics_plan(
    conn: &Connection,
    plan: &MetricsSqlPlan,
    prepare_ctx: &'static str,
    query_ctx: &'static str,
    iterate_ctx: &'static str,
) -> Result<Vec<MetricRecord>, CoreError> {
    let mut stmt = conn
        .prepare(&plan.sql)
        .map_err(|err| sqlite_err(prepare_ctx, err))?;

    let mut rows = stmt
        .query(params_from_iter(plan.bound_values.iter()))
        .map_err(|err| sqlite_err(query_ctx, err))?;

    let mut records = Vec::new();
    while let Some(row) = rows.next().map_err(|err| sqlite_err(iterate_ctx, err))? {
        records.push(decode_metric_record(row)?);
    }
    Ok(records)
}

fn query_latest_series_and_anomalies(
    conn: &Connection,
    exp_id: &ExperimentId,
    expanded_names: Option<&[String]>,
) -> Result<Vec<MetricRecord>, CoreError> {
    if matches!(expanded_names, Some([])) {
        return Ok(Vec::new());
    }
    let plan = build_latest_series_and_anomalies_sql_plan(exp_id, expanded_names);
    execute_metrics_plan(
        conn,
        &plan,
        "prepare query_latest_series_and_anomalies",
        "query latest_series_and_anomalies",
        "iterate latest_series_and_anomalies",
    )
}

fn query_earliest_series(
    conn: &Connection,
    exp_id: &ExperimentId,
    expanded_names: Option<&[String]>,
) -> Result<Vec<MetricRecord>, CoreError> {
    if matches!(expanded_names, Some([])) {
        return Ok(Vec::new());
    }
    let plan = build_earliest_series_sql_plan(exp_id, expanded_names);
    execute_metrics_plan(
        conn,
        &plan,
        "prepare query_earliest_series",
        "query earliest_series",
        "iterate earliest_series",
    )
}

fn merge_retained_metrics(
    latest_desc: Vec<MetricRecord>,
    required_desc: Vec<MetricRecord>,
    anchors_asc: Vec<MetricRecord>,
    limit: usize,
) -> Vec<MetricRecord> {
    let existing_ids: HashSet<i64> = latest_desc.iter().map(|rec| rec.metric_id).collect();
    if latest_desc.len() <= limit
        && required_desc
            .iter()
            .all(|rec| existing_ids.contains(&rec.metric_id))
        && anchors_asc
            .iter()
            .all(|rec| existing_ids.contains(&rec.metric_id))
    {
        let mut out = latest_desc;
        out.reverse();
        return out;
    }

    let total_candidates = latest_desc
        .len()
        .saturating_add(required_desc.len())
        .saturating_add(anchors_asc.len());
    let capacity = limit.min(total_candidates);
    let mut merged = Vec::with_capacity(capacity);
    let mut included_ids = HashSet::with_capacity(capacity);

    for rec in required_desc {
        if merged.len() >= limit {
            break;
        }
        if included_ids.insert(rec.metric_id) {
            merged.push(rec);
        }
    }

    for rec in anchors_asc {
        if merged.len() >= limit {
            break;
        }
        if included_ids.insert(rec.metric_id) {
            merged.push(rec);
        }
    }

    for rec in latest_desc {
        if merged.len() >= limit {
            break;
        }
        if included_ids.insert(rec.metric_id) {
            merged.push(rec);
        }
    }

    merged.sort_by_key(|rec| rec.metric_id);
    merged
}

struct FtsSearchParams<'a> {
    escaped_query: &'a str,
    exp_id: &'a ExperimentId,
    stream: Option<&'a str>,
    after_seq: Option<i64>,
    terms: &'a [String],
    limit: u32,
}

struct FtsSqlPlan {
    sql: String,
    bound_values: Vec<Value>,
    rust_ascii_exact_terms: Vec<String>,
    rust_unicode_exact_terms: Vec<String>,
}

fn build_fts_sql_plan(params_in: &FtsSearchParams<'_>) -> FtsSqlPlan {
    let mut partitioned = partition_exact_substring_terms(params_in.terms);
    let rust_ascii_exact_terms = if partitioned.ascii_lower.len() > MAX_SQL_ASCII_TERM_PREDICATES {
        partitioned
            .ascii_lower
            .split_off(MAX_SQL_ASCII_TERM_PREDICATES)
    } else {
        Vec::new()
    };
    let sql_ascii_exact_terms = partitioned.ascii_lower;
    let rust_unicode_exact_terms = partitioned.unicode_lower;
    let needs_rust_exact_filter =
        !rust_ascii_exact_terms.is_empty() || !rust_unicode_exact_terms.is_empty();

    let mut sql = String::from(
        "SELECT \
             c.chunk_id, c.exp_id, c.stream, c.seq, c.raw_bytes, c.compacted_bytes, \
             c.raw_line_count, c.compacted_line_count, c.has_fatal_trace, \
             c.content_text, c.artifact_ref, c.created_at_ms \
         FROM log_chunks_fts \
         INNER JOIN log_chunks c ON c.chunk_id = log_chunks_fts.rowid \
         WHERE log_chunks_fts MATCH ?1 \
           AND c.exp_id = ?2 \
           AND (?3 IS NULL OR c.stream = ?3) \
           AND (?4 IS NULL OR c.seq > ?4)",
    );

    let mut bound_values = Vec::with_capacity(5 + sql_ascii_exact_terms.len());
    bound_values.push(Value::Text(params_in.escaped_query.to_owned()));
    bound_values.push(Value::Text(params_in.exp_id.as_str().to_owned()));
    bound_values.push(
        params_in
            .stream
            .map_or(Value::Null, |s| Value::Text(s.to_owned())),
    );
    bound_values.push(params_in.after_seq.map_or(Value::Null, Value::Integer));

    for ascii_term in sql_ascii_exact_terms {
        let idx = bound_values.len() + 1;
        sql.push_str(&format!(" AND instr(lower(c.content_text), ?{idx}) > 0"));
        bound_values.push(Value::Text(ascii_term));
    }

    sql.push_str(" ORDER BY c.seq ASC, c.chunk_id ASC");

    if !needs_rust_exact_filter {
        let idx = bound_values.len() + 1;
        sql.push_str(&format!(" LIMIT ?{idx}"));
        bound_values.push(Value::Integer(u32_to_i64(params_in.limit)));
    }
    sql.push(';');

    FtsSqlPlan {
        sql,
        bound_values,
        rust_ascii_exact_terms,
        rust_unicode_exact_terms,
    }
}

struct FallbackSearchParams<'a> {
    exp_id: &'a ExperimentId,
    stream: Option<&'a str>,
    after_seq: Option<i64>,
    max_seq: Option<i64>,
    terms: &'a [String],
    fts_keys: &'a [(u64, i64)],
    limit: usize,
}

struct FallbackSqlPlan {
    sql: String,
    bound_values: Vec<Value>,
    exclude_fts_in_sql: bool,
    rust_ascii_terms: Vec<String>,
    rust_unicode_terms: Vec<String>,
}

fn build_fallback_sql_plan(
    params_in: &FallbackSearchParams<'_>,
) -> Result<FallbackSqlPlan, CoreError> {
    let mut partitioned = partition_search_terms(params_in.terms);
    let rust_ascii_terms = if partitioned.ascii_lower.len() > MAX_SQL_ASCII_TERM_PREDICATES {
        partitioned
            .ascii_lower
            .split_off(MAX_SQL_ASCII_TERM_PREDICATES)
    } else {
        Vec::new()
    };
    let sql_ascii_terms = partitioned.ascii_lower;
    let rust_unicode_terms = partitioned.unicode_lower;

    let exclude_fts_in_sql =
        !params_in.fts_keys.is_empty() && params_in.fts_keys.len() <= MAX_SQL_EXCLUDED_IDS;
    let needs_rust_text_filter = !rust_ascii_terms.is_empty() || !rust_unicode_terms.is_empty();
    let can_push_sql_limit =
        !needs_rust_text_filter && (params_in.fts_keys.is_empty() || exclude_fts_in_sql);

    let mut sql = format!(
        "SELECT {LOG_CHUNK_COLUMNS} \
         FROM log_chunks \
         WHERE exp_id = ?1"
    );
    let excluded_capacity = if exclude_fts_in_sql {
        params_in.fts_keys.len()
    } else {
        0
    };
    let mut bound_values = Vec::with_capacity(5 + sql_ascii_terms.len() + excluded_capacity);
    bound_values.push(Value::Text(params_in.exp_id.as_str().to_owned()));

    if let Some(stream) = params_in.stream {
        let idx = bound_values.len() + 1;
        sql.push_str(&format!(" AND stream = ?{idx}"));
        bound_values.push(Value::Text(stream.to_owned()));
    }

    if let Some(after_seq) = params_in.after_seq {
        let idx = bound_values.len() + 1;
        sql.push_str(&format!(" AND seq > ?{idx}"));
        bound_values.push(Value::Integer(after_seq));
    }

    if let Some(max_seq) = params_in.max_seq {
        let idx = bound_values.len() + 1;
        sql.push_str(&format!(" AND seq <= ?{idx}"));
        bound_values.push(Value::Integer(max_seq));
    }

    if exclude_fts_in_sql {
        sql.push_str(" AND chunk_id NOT IN (");
        for (offset, &(_, chunk_id)) in params_in.fts_keys.iter().enumerate() {
            if offset > 0 {
                sql.push_str(", ");
            }
            let idx = bound_values.len() + 1;
            sql.push_str(&format!("?{idx}"));
            bound_values.push(Value::Integer(chunk_id));
        }
        sql.push(')');
    }

    for ascii_term in sql_ascii_terms {
        let idx = bound_values.len() + 1;
        sql.push_str(&format!(" AND instr(lower(content_text), ?{idx}) > 0"));
        bound_values.push(Value::Text(ascii_term));
    }

    sql.push_str(" ORDER BY seq ASC, chunk_id ASC");

    if can_push_sql_limit {
        let limit_i64 = usize_to_i64("search_logs_substring_fallback.limit", params_in.limit)?;
        let idx = bound_values.len() + 1;
        sql.push_str(&format!(" LIMIT ?{idx}"));
        bound_values.push(Value::Integer(limit_i64));
    }
    sql.push(';');

    Ok(FallbackSqlPlan {
        sql,
        bound_values,
        exclude_fts_in_sql,
        rust_ascii_terms,
        rust_unicode_terms,
    })
}

fn search_logs_substring_fallback(
    conn: &Connection,
    params_in: &FallbackSearchParams<'_>,
) -> Result<Vec<LogChunkRecord>, CoreError> {
    if params_in.limit == 0 || params_in.terms.is_empty() {
        return Ok(Vec::new());
    }

    let plan = build_fallback_sql_plan(params_in)?;
    let needs_rust_text_filter =
        !plan.rust_ascii_terms.is_empty() || !plan.rust_unicode_terms.is_empty();

    let mut stmt = conn
        .prepare(&plan.sql)
        .map_err(|err| sqlite_err("prepare search_logs_substring_fallback", err))?;

    let mut rows = stmt
        .query(params_from_iter(plan.bound_values.iter()))
        .map_err(|err| sqlite_err("query search_logs_substring_fallback", err))?;

    let mut fallback_hits = Vec::new();
    let mut fts_passed = 0usize;

    while let Some(row) = rows
        .next()
        .map_err(|err| sqlite_err("iterate search_logs_substring_fallback", err))?
    {
        let chunk_id: i64 = row
            .get(0)
            .map_err(|err| sqlite_err("decode fallback log_chunks.chunk_id", err))?;
        let seq_raw: i64 = row
            .get(3)
            .map_err(|err| sqlite_err("decode fallback log_chunks.seq", err))?;
        let seq = i64_to_u64("log_chunks.seq", seq_raw)?;
        if !plan.exclude_fts_in_sql && params_in.fts_keys.binary_search(&(seq, chunk_id)).is_ok() {
            continue;
        }

        while let Some(&fts_key) = params_in.fts_keys.get(fts_passed) {
            if fts_key < (seq, chunk_id) {
                fts_passed += 1;
            } else {
                break;
            }
        }
        if fts_passed + fallback_hits.len() >= params_in.limit {
            break;
        }

        if needs_rust_text_filter {
            let content_text = row
                .get_ref(9)
                .map_err(|err| sqlite_err("read fallback log_chunks.content_text", err))?
                .as_str()
                .map_err(|err| corrupted_row("log_chunks.content_text", err.to_string()))?;

            if !plan.rust_ascii_terms.is_empty()
                && !matches_all_terms_ignore_ascii_case(content_text, &plan.rust_ascii_terms)
            {
                continue;
            }
            if !plan.rust_unicode_terms.is_empty()
                && !matches_all_lowercase_terms(content_text, &plan.rust_unicode_terms)
            {
                continue;
            }
        }

        fallback_hits.push(decode_log_chunk(row)?);
        if fts_passed + fallback_hits.len() >= params_in.limit {
            break;
        }
    }

    Ok(fallback_hits)
}

fn try_truncate_wal_checkpoint(conn: &Connection) {
    let _ = conn.query_row(
        "PRAGMA main.wal_checkpoint(TRUNCATE);",
        [],
        |row| -> rusqlite::Result<(i64, i64, i64)> { Ok((row.get(0)?, row.get(1)?, row.get(2)?)) },
    );
}

struct NormalizedMetric<'a> {
    name: &'a str,
    step: Option<i64>,
    epoch: Option<i64>,
    value_f64: Option<f64>,
    special_value: Option<MetricSpecialValue>,
    unit: Option<&'a str>,
    is_anomaly: bool,
}

fn normalize_metric_for_storage(
    metric: &ExtractedMetric,
) -> Result<NormalizedMetric<'_>, CoreError> {
    if metric.name.trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "metric name must not be empty".to_owned(),
        ));
    }
    let (value_f64, special_value, is_anomaly) = match (metric.value_f64, metric.special_value) {
        (Some(val), None) => {
            if val.is_nan() {
                (None, Some(MetricSpecialValue::Nan), true)
            } else if val.is_infinite() {
                let special = if val.is_sign_positive() {
                    MetricSpecialValue::PosInf
                } else {
                    MetricSpecialValue::NegInf
                };
                (None, Some(special), true)
            } else {
                (Some(val), None, metric.is_anomaly)
            }
        }
        (None, Some(special)) => (None, Some(special), metric.is_anomaly),
        (Some(_), Some(_)) => {
            return Err(CoreError::InvalidInput(format!(
                "metric '{}' cannot set both value_f64 and special_value",
                metric.name
            )));
        }
        (None, None) => {
            return Err(CoreError::InvalidInput(format!(
                "metric '{}' must set either value_f64 or special_value",
                metric.name
            )));
        }
    };

    Ok(NormalizedMetric {
        name: metric.name.as_str(),
        step: metric.step,
        epoch: metric.epoch,
        value_f64,
        special_value,
        unit: metric.unit.as_deref(),
        is_anomaly,
    })
}

fn query_experiment_by_id(
    conn: &Connection,
    exp_id: &ExperimentId,
) -> Result<Option<ExperimentRecord>, CoreError> {
    let sql = format!("SELECT {EXPERIMENT_COLUMNS} FROM experiments WHERE exp_id = ?1;");
    let mut stmt = conn
        .prepare(&sql)
        .map_err(|err| sqlite_err("prepare get_experiment", err))?;
    let mut rows = stmt
        .query(params![exp_id.as_str()])
        .map_err(|err| sqlite_err("query get_experiment", err))?;
    match rows
        .next()
        .map_err(|err| sqlite_err("fetch get_experiment", err))?
    {
        Some(row) => Ok(Some(decode_experiment_record(row)?)),
        None => Ok(None),
    }
}

fn query_by_idempotency_key(
    conn: &Connection,
    workspace_id: &WorkspaceId,
    key: &str,
) -> Result<Option<ExperimentRecord>, CoreError> {
    let sql = format!(
        "SELECT {EXPERIMENT_COLUMNS} \
         FROM experiments \
         WHERE workspace_id = ?1 AND idempotency_key = ?2;"
    );
    let mut stmt = conn
        .prepare(&sql)
        .map_err(|err| sqlite_err("prepare find_by_idempotency_key", err))?;
    let mut rows = stmt
        .query(params![workspace_id.as_str(), key])
        .map_err(|err| sqlite_err("query find_by_idempotency_key", err))?;
    match rows
        .next()
        .map_err(|err| sqlite_err("fetch find_by_idempotency_key", err))?
    {
        Some(row) => Ok(Some(decode_experiment_record(row)?)),
        None => Ok(None),
    }
}

fn decode_experiment_record(row: &Row<'_>) -> Result<ExperimentRecord, CoreError> {
    let exp_id_raw: String = row
        .get(0)
        .map_err(|err| sqlite_err("decode experiments.exp_id", err))?;
    let workspace_id_raw: String = row
        .get(1)
        .map_err(|err| sqlite_err("decode experiments.workspace_id", err))?;
    let name: String = row
        .get(2)
        .map_err(|err| sqlite_err("decode experiments.name", err))?;
    let idempotency_key: Option<String> = row
        .get(3)
        .map_err(|err| sqlite_err("decode experiments.idempotency_key", err))?;
    let command_json: String = row
        .get(4)
        .map_err(|err| sqlite_err("decode experiments.command_json", err))?;
    let cwd_rel: String = row
        .get(5)
        .map_err(|err| sqlite_err("decode experiments.cwd_rel", err))?;
    let env_json: String = row
        .get(6)
        .map_err(|err| sqlite_err("decode experiments.env_json", err))?;
    let target_spec_json: String = row
        .get(7)
        .map_err(|err| sqlite_err("decode experiments.target_spec_json", err))?;
    let timeout_secs_i64: i64 = row
        .get(8)
        .map_err(|err| sqlite_err("decode experiments.timeout_secs", err))?;
    let status_raw: String = row
        .get(9)
        .map_err(|err| sqlite_err("decode experiments.status", err))?;
    let exit_code_raw: Option<i64> = row
        .get(10)
        .map_err(|err| sqlite_err("decode experiments.exit_code", err))?;
    let os_pid_raw: Option<i64> = row
        .get(11)
        .map_err(|err| sqlite_err("decode experiments.os_pid", err))?;
    let attempt_number_raw: i64 = row
        .get(12)
        .map_err(|err| sqlite_err("decode experiments.attempt_number", err))?;
    let parent_exp_id_raw: Option<String> = row
        .get(13)
        .map_err(|err| sqlite_err("decode experiments.parent_exp_id", err))?;
    let recovery_count_raw: i64 = row
        .get(14)
        .map_err(|err| sqlite_err("decode experiments.recovery_count", err))?;
    let created_at_ms: i64 = row
        .get(15)
        .map_err(|err| sqlite_err("decode experiments.created_at_ms", err))?;
    let started_at_ms: Option<i64> = row
        .get(16)
        .map_err(|err| sqlite_err("decode experiments.started_at_ms", err))?;
    let finished_at_ms: Option<i64> = row
        .get(17)
        .map_err(|err| sqlite_err("decode experiments.finished_at_ms", err))?;
    let updated_at_ms: i64 = row
        .get(18)
        .map_err(|err| sqlite_err("decode experiments.updated_at_ms", err))?;

    let exp_id = ExperimentId::new(exp_id_raw)
        .map_err(|err| corrupted_row("experiments.exp_id", err.to_string()))?;
    let workspace_id = WorkspaceId::new(workspace_id_raw)
        .map_err(|err| corrupted_row("experiments.workspace_id", err.to_string()))?;
    let command: Vec<String> = serde_json::from_str(&command_json)
        .map_err(|err| json_err("deserialize experiments.command_json", err))?;
    let env: BTreeMap<String, String> = serde_json::from_str(&env_json)
        .map_err(|err| json_err("deserialize experiments.env_json", err))?;
    let target: ExecTargetSpec = serde_json::from_str(&target_spec_json)
        .map_err(|err| json_err("deserialize experiments.target_spec_json", err))?;
    let timeout_secs = i64_to_u64("experiments.timeout_secs", timeout_secs_i64)?;
    let status = ExperimentStatus::from_str(&status_raw)
        .map_err(|err| corrupted_row("experiments.status", err.to_string()))?;
    let exit_code = match exit_code_raw {
        Some(v) => Some(i64_to_i32("experiments.exit_code", v)?),
        None => None,
    };
    let os_pid = match os_pid_raw {
        Some(v) => Some(i64_to_u32("experiments.os_pid", v)?),
        None => None,
    };
    let attempt_number = i64_to_u32("experiments.attempt_number", attempt_number_raw)?;
    let parent_exp_id = match parent_exp_id_raw {
        Some(raw) => Some(
            ExperimentId::new(raw)
                .map_err(|err| corrupted_row("experiments.parent_exp_id", err.to_string()))?,
        ),
        None => None,
    };
    let recovery_count = i64_to_u32("experiments.recovery_count", recovery_count_raw)?;

    Ok(ExperimentRecord {
        exp_id,
        workspace_id,
        name,
        idempotency_key,
        command,
        cwd_rel,
        env,
        target,
        timeout_secs,
        status,
        exit_code,
        os_pid,
        attempt_number,
        parent_exp_id,
        recovery_count,
        created_at_ms,
        started_at_ms,
        finished_at_ms,
        updated_at_ms,
    })
}

fn decode_experiment_brief(row: &Row<'_>) -> Result<ExperimentBrief, CoreError> {
    let exp_id_raw: String = row
        .get(0)
        .map_err(|err| sqlite_err("decode brief.exp_id", err))?;
    let name: String = row
        .get(1)
        .map_err(|err| sqlite_err("decode brief.name", err))?;
    let status_raw: String = row
        .get(2)
        .map_err(|err| sqlite_err("decode brief.status", err))?;
    let exit_code_raw: Option<i64> = row
        .get(3)
        .map_err(|err| sqlite_err("decode brief.exit_code", err))?;
    let updated_at_ms: i64 = row
        .get(4)
        .map_err(|err| sqlite_err("decode brief.updated_at_ms", err))?;

    let exp_id = ExperimentId::new(exp_id_raw)
        .map_err(|err| corrupted_row("experiments.exp_id", err.to_string()))?;
    let status = ExperimentStatus::from_str(&status_raw)
        .map_err(|err| corrupted_row("experiments.status", err.to_string()))?;
    let exit_code = match exit_code_raw {
        Some(v) => Some(i64_to_i32("experiments.exit_code", v)?),
        None => None,
    };

    Ok(ExperimentBrief {
        exp_id,
        name,
        status,
        exit_code,
        updated_at_ms,
    })
}

fn decode_experiment_event(row: &Row<'_>) -> Result<ExperimentEventRecord, CoreError> {
    let event_id: i64 = row
        .get(0)
        .map_err(|err| sqlite_err("decode experiment_events.event_id", err))?;
    let exp_id_raw: String = row
        .get(1)
        .map_err(|err| sqlite_err("decode experiment_events.exp_id", err))?;
    let seq_raw: i64 = row
        .get(2)
        .map_err(|err| sqlite_err("decode experiment_events.seq", err))?;
    let from_status_raw: Option<String> = row
        .get(3)
        .map_err(|err| sqlite_err("decode experiment_events.from_status", err))?;
    let to_status_raw: String = row
        .get(4)
        .map_err(|err| sqlite_err("decode experiment_events.to_status", err))?;
    let reason: String = row
        .get(5)
        .map_err(|err| sqlite_err("decode experiment_events.reason", err))?;
    let created_at_ms: i64 = row
        .get(6)
        .map_err(|err| sqlite_err("decode experiment_events.created_at_ms", err))?;

    let exp_id = ExperimentId::new(exp_id_raw)
        .map_err(|err| corrupted_row("experiment_events.exp_id", err.to_string()))?;
    let seq = i64_to_u64("experiment_events.seq", seq_raw)?;
    let from_status = match from_status_raw {
        Some(raw) => Some(
            ExperimentStatus::from_str(&raw)
                .map_err(|err| corrupted_row("experiment_events.from_status", err.to_string()))?,
        ),
        None => None,
    };
    let to_status = ExperimentStatus::from_str(&to_status_raw)
        .map_err(|err| corrupted_row("experiment_events.to_status", err.to_string()))?;

    Ok(ExperimentEventRecord {
        event_id,
        exp_id,
        seq,
        from_status,
        to_status,
        reason,
        created_at_ms,
    })
}

fn decode_log_chunk(row: &Row<'_>) -> Result<LogChunkRecord, CoreError> {
    let chunk_id: i64 = row
        .get(0)
        .map_err(|err| sqlite_err("decode log_chunks.chunk_id", err))?;
    let exp_id_raw: String = row
        .get(1)
        .map_err(|err| sqlite_err("decode log_chunks.exp_id", err))?;
    let stream_raw: String = row
        .get(2)
        .map_err(|err| sqlite_err("decode log_chunks.stream", err))?;
    let seq_raw: i64 = row
        .get(3)
        .map_err(|err| sqlite_err("decode log_chunks.seq", err))?;
    let raw_bytes_raw: i64 = row
        .get(4)
        .map_err(|err| sqlite_err("decode log_chunks.raw_bytes", err))?;
    let compacted_bytes_raw: i64 = row
        .get(5)
        .map_err(|err| sqlite_err("decode log_chunks.compacted_bytes", err))?;
    let raw_line_count_raw: i64 = row
        .get(6)
        .map_err(|err| sqlite_err("decode log_chunks.raw_line_count", err))?;
    let compacted_line_count_raw: i64 = row
        .get(7)
        .map_err(|err| sqlite_err("decode log_chunks.compacted_line_count", err))?;
    let has_fatal_trace_raw: i64 = row
        .get(8)
        .map_err(|err| sqlite_err("decode log_chunks.has_fatal_trace", err))?;
    let content_text: String = row
        .get(9)
        .map_err(|err| sqlite_err("decode log_chunks.content_text", err))?;
    let artifact_ref_raw: Option<String> = row
        .get(10)
        .map_err(|err| sqlite_err("decode log_chunks.artifact_ref", err))?;
    let created_at_ms: i64 = row
        .get(11)
        .map_err(|err| sqlite_err("decode log_chunks.created_at_ms", err))?;

    let exp_id = ExperimentId::new(exp_id_raw)
        .map_err(|err| corrupted_row("log_chunks.exp_id", err.to_string()))?;
    let stream = LogStream::from_str(&stream_raw)
        .map_err(|err| corrupted_row("log_chunks.stream", err.to_string()))?;
    let seq = i64_to_u64("log_chunks.seq", seq_raw)?;
    let raw_bytes = i64_to_usize("log_chunks.raw_bytes", raw_bytes_raw)?;
    let compacted_bytes = i64_to_usize("log_chunks.compacted_bytes", compacted_bytes_raw)?;
    let raw_line_count = i64_to_usize("log_chunks.raw_line_count", raw_line_count_raw)?;
    let compacted_line_count =
        i64_to_usize("log_chunks.compacted_line_count", compacted_line_count_raw)?;
    let artifact_ref = match artifact_ref_raw {
        Some(raw) => Some(
            ArtifactRef::new(raw)
                .map_err(|err| corrupted_row("log_chunks.artifact_ref", err.to_string()))?,
        ),
        None => None,
    };

    Ok(LogChunkRecord {
        chunk_id,
        exp_id,
        stream,
        seq,
        raw_bytes,
        compacted_bytes,
        raw_line_count,
        compacted_line_count,
        has_fatal_trace: has_fatal_trace_raw != 0,
        content_text,
        artifact_ref,
        created_at_ms,
    })
}

fn decode_metric_record(row: &Row<'_>) -> Result<MetricRecord, CoreError> {
    let metric_id: i64 = row
        .get(0)
        .map_err(|err| sqlite_err("decode metrics.metric_id", err))?;
    let exp_id_raw: String = row
        .get(1)
        .map_err(|err| sqlite_err("decode metrics.exp_id", err))?;
    let name: String = row
        .get(2)
        .map_err(|err| sqlite_err("decode metrics.name", err))?;
    let step: Option<i64> = row
        .get(3)
        .map_err(|err| sqlite_err("decode metrics.step", err))?;
    let epoch: Option<i64> = row
        .get(4)
        .map_err(|err| sqlite_err("decode metrics.epoch", err))?;
    let value_f64: Option<f64> = row
        .get(5)
        .map_err(|err| sqlite_err("decode metrics.value_f64", err))?;
    let special_value_raw: Option<String> = row
        .get(6)
        .map_err(|err| sqlite_err("decode metrics.special_value", err))?;
    let unit: Option<String> = row
        .get(7)
        .map_err(|err| sqlite_err("decode metrics.unit", err))?;
    let is_anomaly_raw: i64 = row
        .get(8)
        .map_err(|err| sqlite_err("decode metrics.is_anomaly", err))?;
    let source_seq_raw: i64 = row
        .get(9)
        .map_err(|err| sqlite_err("decode metrics.source_seq", err))?;
    let recorded_at_ms: i64 = row
        .get(10)
        .map_err(|err| sqlite_err("decode metrics.recorded_at_ms", err))?;

    let exp_id = ExperimentId::new(exp_id_raw)
        .map_err(|err| corrupted_row("metrics.exp_id", err.to_string()))?;
    let special_value = match special_value_raw {
        Some(raw) => Some(
            MetricSpecialValue::from_str(&raw)
                .map_err(|err| corrupted_row("metrics.special_value", err.to_string()))?,
        ),
        None => None,
    };
    let source_seq = i64_to_u64("metrics.source_seq", source_seq_raw)?;

    Ok(MetricRecord {
        metric_id,
        exp_id,
        name,
        step,
        epoch,
        value_f64,
        special_value,
        unit,
        is_anomaly: is_anomaly_raw != 0,
        source_seq,
        recorded_at_ms,
    })
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use siftrun_core::SQLITE_SCHEMA_VERSION;

    use super::SqliteExperimentStore;

    struct TempFileGuard {
        dir: PathBuf,
        db_path: PathBuf,
    }

    impl TempFileGuard {
        fn new(label: &str) -> Result<Self, Box<dyn Error>> {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let pid = std::process::id();
            let dir = std::env::temp_dir().join(format!("siftrun_pragma_{label}_{pid}_{nanos}"));
            std::fs::create_dir_all(&dir)?;
            let db_path = dir.join("state.sqlite3");
            Ok(Self { dir, db_path })
        }
    }

    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn opened_connections_apply_wal_autocheckpoint_and_cache_size_pragmas()
    -> Result<(), Box<dyn Error>> {
        let temp = TempFileGuard::new("file_backed")?;
        let file_store = SqliteExperimentStore::open(&temp.db_path)?;
        {
            let conn = file_store.lock_conn()?;
            let journal_mode: String = conn.query_row("PRAGMA journal_mode;", [], |r| r.get(0))?;
            assert_eq!(journal_mode.to_ascii_lowercase(), "wal");
            let synchronous: i64 = conn.query_row("PRAGMA synchronous;", [], |r| r.get(0))?;
            assert_eq!(synchronous, 1);
            let foreign_keys: i64 = conn.query_row("PRAGMA foreign_keys;", [], |r| r.get(0))?;
            assert_eq!(foreign_keys, 1);
            let busy_timeout: i64 = conn.query_row("PRAGMA busy_timeout;", [], |r| r.get(0))?;
            assert_eq!(busy_timeout, 5000);
            let temp_store: i64 = conn.query_row("PRAGMA temp_store;", [], |r| r.get(0))?;
            assert_eq!(temp_store, 2);
            let wal_autocheckpoint: i64 =
                conn.query_row("PRAGMA wal_autocheckpoint;", [], |r| r.get(0))?;
            assert_eq!(wal_autocheckpoint, 256);
            let journal_size_limit: i64 =
                conn.query_row("PRAGMA journal_size_limit;", [], |r| r.get(0))?;
            assert_eq!(journal_size_limit, 1_048_576);
            let cache_size: i64 = conn.query_row("PRAGMA cache_size;", [], |r| r.get(0))?;
            assert_eq!(cache_size, -16000);
            let user_version: i64 = conn.query_row("PRAGMA user_version;", [], |r| r.get(0))?;
            assert_eq!(user_version, i64::from(SQLITE_SCHEMA_VERSION));
        }

        let mem_store = SqliteExperimentStore::open_in_memory()?;
        {
            let conn = mem_store.lock_conn()?;
            let wal_autocheckpoint: i64 =
                conn.query_row("PRAGMA wal_autocheckpoint;", [], |r| r.get(0))?;
            assert_eq!(wal_autocheckpoint, 256);
            let journal_size_limit: i64 =
                conn.query_row("PRAGMA journal_size_limit;", [], |r| r.get(0))?;
            assert_eq!(journal_size_limit, 1_048_576);
            let cache_size: i64 = conn.query_row("PRAGMA cache_size;", [], |r| r.get(0))?;
            assert_eq!(cache_size, -16000);
            let foreign_keys: i64 = conn.query_row("PRAGMA foreign_keys;", [], |r| r.get(0))?;
            assert_eq!(foreign_keys, 1);
        }

        Ok(())
    }

    #[test]
    fn terminal_transition_succeeds_when_wal_checkpoint_encounters_active_reader()
    -> Result<(), Box<dyn Error>> {
        use std::collections::BTreeMap;

        use rusqlite::Connection;
        use siftrun_core::{
            CONFIG_SCHEMA_VERSION, ExecTargetSpec, ExperimentId, ExperimentStatus, ExperimentStore,
            NewExperiment, StatusTransition, WorkspaceId, WorkspaceRecord,
        };

        let temp = TempFileGuard::new("busy_checkpoint")?;
        let store = SqliteExperimentStore::open(&temp.db_path)?;
        {
            let conn = store.lock_conn()?;
            conn.execute_batch("PRAGMA busy_timeout = 20;")?;
        }

        let ws = WorkspaceRecord {
            workspace_id: WorkspaceId::new("ws_busy_ckpt")?,
            root_path: "/workspace/busy".to_owned(),
            config_version: CONFIG_SCHEMA_VERSION,
            created_at_ms: 1000,
            updated_at_ms: 1000,
        };
        store.ensure_workspace(&ws)?;

        let exp = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new("exp_busy_ckpt")?,
            workspace_id: ws.workspace_id,
            name: "busy-ckpt".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 60,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 1000,
        })?;
        store.transition_status(&StatusTransition {
            exp_id: exp.exp_id.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Running,
            reason: "start".to_owned(),
            exit_code: None,
            os_pid: Some(42),
            now_ms: 1100,
        })?;

        let reader = Connection::open(&temp.db_path)?;
        reader.execute_batch("BEGIN DEFERRED; SELECT COUNT(*) FROM experiments;")?;

        let timed_out = store.transition_status(&StatusTransition {
            exp_id: exp.exp_id.clone(),
            expected_from: ExperimentStatus::Running,
            to_status: ExperimentStatus::TimedOut,
            reason: "deadline exceeded".to_owned(),
            exit_code: None,
            os_pid: None,
            now_ms: 1200,
        })?;
        assert_eq!(timed_out.status, ExperimentStatus::TimedOut);

        reader.execute_batch("ROLLBACK;")?;
        drop(reader);

        let reloaded = store
            .get_experiment(&exp.exp_id)?
            .ok_or("expected timed_out experiment")?;
        assert_eq!(reloaded.status, ExperimentStatus::TimedOut);
        Ok(())
    }

    #[test]
    fn fallback_sql_plan_pushes_ascii_terms_exclusions_limit_and_uses_index()
    -> Result<(), Box<dyn Error>> {
        use rusqlite::params_from_iter;
        use rusqlite::types::Value;
        use siftrun_core::ExperimentId;

        use super::{FallbackSearchParams, build_fallback_sql_plan};
        use crate::fts::extract_search_terms;

        let exp_id = ExperimentId::new("exp_plan")?;
        let fts_keys = vec![(2u64, 11i64), (5u64, 29i64)];
        let ascii_terms = extract_search_terms("NCCL timeout");
        let ascii_plan = build_fallback_sql_plan(&FallbackSearchParams {
            exp_id: &exp_id,
            stream: Some("stderr"),
            after_seq: Some(1),
            max_seq: None,
            terms: &ascii_terms,
            fts_keys: &fts_keys,
            limit: 5,
        })?;
        assert!(ascii_plan.exclude_fts_in_sql);
        assert!(ascii_plan.rust_ascii_terms.is_empty());
        assert!(ascii_plan.rust_unicode_terms.is_empty());
        assert!(ascii_plan.sql.contains("AND stream = ?2"));
        assert!(ascii_plan.sql.contains("AND seq > ?3"));
        assert!(ascii_plan.sql.contains("AND chunk_id NOT IN (?4, ?5)"));
        assert!(
            ascii_plan
                .sql
                .contains("AND instr(lower(content_text), ?6) > 0")
        );
        assert!(
            ascii_plan
                .sql
                .contains("AND instr(lower(content_text), ?7) > 0")
        );
        assert!(
            ascii_plan
                .sql
                .contains("ORDER BY seq ASC, chunk_id ASC LIMIT ?8;")
        );
        assert_eq!(
            ascii_plan.bound_values,
            vec![
                Value::Text("exp_plan".to_owned()),
                Value::Text("stderr".to_owned()),
                Value::Integer(1),
                Value::Integer(11),
                Value::Integer(29),
                Value::Text("timeout".to_owned()),
                Value::Text("nccl".to_owned()),
                Value::Integer(5),
            ]
        );

        let store = SqliteExperimentStore::open_in_memory()?;
        {
            let conn = store.lock_conn()?;
            let explain_stream_sql = format!("EXPLAIN QUERY PLAN {}", ascii_plan.sql);
            let mut stmt = conn.prepare(&explain_stream_sql)?;
            let mut rows = stmt.query(params_from_iter(ascii_plan.bound_values.iter()))?;
            let mut details = Vec::new();
            while let Some(row) = rows.next()? {
                let detail: String = row.get(3)?;
                details.push(detail);
            }
            let combined = details.join(" | ");
            assert!(
                combined.contains("USING INDEX"),
                "expected index scan with stream filter, got: {combined}"
            );
            assert!(
                !combined.contains("TEMP B-TREE"),
                "expected no temp B-tree sort with stream filter, got: {combined}"
            );

            let all_streams_plan = build_fallback_sql_plan(&FallbackSearchParams {
                exp_id: &exp_id,
                stream: None,
                after_seq: Some(1),
                max_seq: None,
                terms: &ascii_terms,
                fts_keys: &fts_keys,
                limit: 5,
            })?;
            let explain_all_sql = format!("EXPLAIN QUERY PLAN {}", all_streams_plan.sql);
            let mut stmt_all = conn.prepare(&explain_all_sql)?;
            let mut rows_all =
                stmt_all.query(params_from_iter(all_streams_plan.bound_values.iter()))?;
            let mut details_all = Vec::new();
            while let Some(row) = rows_all.next()? {
                let detail: String = row.get(3)?;
                details_all.push(detail);
            }
            let combined_all = details_all.join(" | ");
            assert!(
                combined_all.contains("idx_log_chunks_exp_seq"),
                "expected index scan on idx_log_chunks_exp_seq, got: {combined_all}"
            );
            assert!(
                !combined_all.contains("TEMP B-TREE"),
                "expected no temp B-tree sort without stream filter, got: {combined_all}"
            );
        }

        let mixed_terms = extract_search_terms("NCCL 进度");
        let mixed_plan = build_fallback_sql_plan(&FallbackSearchParams {
            exp_id: &exp_id,
            stream: None,
            after_seq: None,
            max_seq: None,
            terms: &mixed_terms,
            fts_keys: &[],
            limit: 5,
        })?;
        assert!(!mixed_plan.exclude_fts_in_sql);
        assert!(mixed_plan.rust_ascii_terms.is_empty());
        assert_eq!(mixed_plan.rust_unicode_terms, vec!["进度".to_owned()]);
        assert!(
            mixed_plan
                .sql
                .contains("AND instr(lower(content_text), ?2) > 0")
        );
        assert!(!mixed_plan.sql.contains("LIMIT"));
        assert!(!mixed_plan.sql.contains("NOT IN"));
        assert!(!mixed_plan.sql.contains("进度"));

        let injection_terms = extract_search_terms("O'Reilly 100% layer_3 a*b");
        let injection_plan = build_fallback_sql_plan(&FallbackSearchParams {
            exp_id: &exp_id,
            stream: None,
            after_seq: None,
            max_seq: None,
            terms: &injection_terms,
            fts_keys: &[],
            limit: 10,
        })?;
        assert!(!injection_plan.sql.contains("o'reilly"));
        assert!(!injection_plan.sql.contains("100%"));
        assert!(!injection_plan.sql.contains("layer_3"));
        assert!(!injection_plan.sql.contains("a*b"));
        assert!(
            injection_plan
                .bound_values
                .contains(&Value::Text("o'reilly".to_owned()))
        );
        assert!(
            injection_plan
                .bound_values
                .contains(&Value::Text("100%".to_owned()))
        );
        assert!(
            injection_plan
                .bound_values
                .contains(&Value::Text("layer_3".to_owned()))
        );
        assert!(
            injection_plan
                .bound_values
                .contains(&Value::Text("a*b".to_owned()))
        );
        Ok(())
    }

    #[test]
    fn query_metrics_sql_plan_uses_descending_limit_and_index_without_schema_change()
    -> Result<(), Box<dyn Error>> {
        use rusqlite::params_from_iter;
        use rusqlite::types::Value;
        use siftrun_core::{ExperimentId, MetricQuery};

        use super::build_metrics_sql_plan;

        let exp_id = ExperimentId::new("exp_metrics_plan")?;
        let unfiltered_plan = build_metrics_sql_plan(&MetricQuery {
            exp_id: exp_id.clone(),
            names: None,
            limit: 50,
        });
        assert!(
            unfiltered_plan
                .sql
                .contains("ORDER BY metric_id DESC LIMIT ?2;")
        );

        let filtered_plan = build_metrics_sql_plan(&MetricQuery {
            exp_id: exp_id.clone(),
            names: Some(vec!["train/loss".to_owned(), "val/acc@1".to_owned()]),
            limit: 20,
        });
        assert!(
            filtered_plan
                .sql
                .contains("AND name IN (?2, ?3) ORDER BY metric_id DESC LIMIT ?4;")
        );
        assert_eq!(
            filtered_plan.bound_values,
            vec![
                Value::Text("exp_metrics_plan".to_owned()),
                Value::Text("train/loss".to_owned()),
                Value::Text("val/acc@1".to_owned()),
                Value::Integer(20),
            ]
        );

        let single_lower_plan = build_metrics_sql_plan(&MetricQuery {
            exp_id: exp_id.clone(),
            names: Some(vec!["train/loss".to_owned()]),
            limit: 10,
        });
        assert!(
            single_lower_plan
                .sql
                .contains("AND name IN (?2) ORDER BY metric_id DESC LIMIT ?3;")
        );
        assert_eq!(
            single_lower_plan.bound_values,
            vec![
                Value::Text("exp_metrics_plan".to_owned()),
                Value::Text("train/loss".to_owned()),
                Value::Integer(10),
            ]
        );

        let expanded_plan = build_metrics_sql_plan(&MetricQuery {
            exp_id: exp_id.clone(),
            names: Some(vec![
                "Acc@1".to_owned(),
                "coco/bbox_mAP".to_owned(),
                "Val_Loss".to_owned(),
            ]),
            limit: 20,
        });
        assert!(
            expanded_plan
                .sql
                .contains("AND name IN (?2, ?3, ?4, ?5, ?6, ?7) ORDER BY metric_id DESC LIMIT ?8;")
        );
        assert!(!expanded_plan.sql.contains("Acc@1"));
        assert!(!expanded_plan.sql.contains("LOWER("));
        assert_eq!(
            expanded_plan.bound_values,
            vec![
                Value::Text("exp_metrics_plan".to_owned()),
                Value::Text("Acc@1".to_owned()),
                Value::Text("acc@1".to_owned()),
                Value::Text("coco/bbox_mAP".to_owned()),
                Value::Text("coco/bbox_map".to_owned()),
                Value::Text("Val_Loss".to_owned()),
                Value::Text("val_loss".to_owned()),
                Value::Integer(20),
            ]
        );

        let dedup_plan = build_metrics_sql_plan(&MetricQuery {
            exp_id,
            names: Some(vec![
                "CustomScore".to_owned(),
                "customscore".to_owned(),
                "CustomScore".to_owned(),
            ]),
            limit: 15,
        });
        assert!(
            dedup_plan
                .sql
                .contains("AND name IN (?2, ?3) ORDER BY metric_id DESC LIMIT ?4;")
        );
        assert_eq!(
            dedup_plan.bound_values,
            vec![
                Value::Text("exp_metrics_plan".to_owned()),
                Value::Text("CustomScore".to_owned()),
                Value::Text("customscore".to_owned()),
                Value::Integer(15),
            ]
        );

        let store = SqliteExperimentStore::open_in_memory()?;
        {
            let conn = store.lock_conn()?;
            let user_version: i64 = conn.query_row("PRAGMA user_version;", [], |r| r.get(0))?;
            assert_eq!(user_version, i64::from(SQLITE_SCHEMA_VERSION));

            for (label, plan) in [
                ("unfiltered", unfiltered_plan),
                ("filtered", filtered_plan),
                ("expanded", expanded_plan),
                ("dedup", dedup_plan),
            ] {
                let explain_sql = format!("EXPLAIN QUERY PLAN {}", plan.sql);
                let mut stmt = conn.prepare(&explain_sql)?;
                let mut rows = stmt.query(params_from_iter(plan.bound_values.iter()))?;
                let mut details = Vec::new();
                while let Some(row) = rows.next()? {
                    let detail: String = row.get(3)?;
                    details.push(detail);
                }
                let combined = details.join(" | ");
                assert!(
                    combined.contains("idx_metrics_exp_name_step"),
                    "expected {label} query_metrics to use idx_metrics_exp_name_step, got: {combined}"
                );
                assert!(
                    !combined.contains("SCAN metrics"),
                    "expected {label} query_metrics to avoid full table scan, got: {combined}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn latest_series_and_anomalies_sql_plan_uses_index_without_full_table_scan()
    -> Result<(), Box<dyn Error>> {
        use rusqlite::params;

        use super::LATEST_SERIES_AND_ANOMALIES_SQL;

        let store = SqliteExperimentStore::open_in_memory()?;
        let conn = store.lock_conn()?;
        let explain_sql = format!("EXPLAIN QUERY PLAN {LATEST_SERIES_AND_ANOMALIES_SQL}");
        let mut stmt = conn.prepare(&explain_sql)?;
        let mut rows = stmt.query(params!["exp_retention_plan"])?;
        let mut details = Vec::new();
        while let Some(row) = rows.next()? {
            let detail: String = row.get(3)?;
            details.push(detail);
        }
        let combined = details.join(" | ");
        assert!(
            combined.contains("idx_metrics_exp_name_step"),
            "expected retention query to use idx_metrics_exp_name_step, got: {combined}"
        );
        assert!(
            !combined.contains("SCAN metrics"),
            "expected retention query to avoid full table scan, got: {combined}"
        );
        Ok(())
    }

    #[test]
    fn filtered_retention_and_earliest_anchor_sql_plans_use_index_and_parameterized_bindings()
    -> Result<(), Box<dyn Error>> {
        use rusqlite::params_from_iter;
        use rusqlite::types::Value;
        use siftrun_core::ExperimentId;

        use super::{
            build_earliest_series_sql_plan, build_latest_series_and_anomalies_sql_plan,
            expand_metric_query_names,
        };

        let exp_id = ExperimentId::new("exp_filtered_anchor_plan")?;
        let expanded = expand_metric_query_names(&[
            "Train/Loss".to_owned(),
            "Val/Acc@1".to_owned(),
            "O'Reilly/metric".to_owned(),
        ]);

        let filtered_latest = build_latest_series_and_anomalies_sql_plan(&exp_id, Some(&expanded));
        assert!(!filtered_latest.sql.contains("Train/Loss"));
        assert!(!filtered_latest.sql.contains("O'Reilly"));
        assert!(
            filtered_latest
                .sql
                .contains("WHERE exp_id = ?1 AND name IN (?2, ?3, ?4, ?5, ?6, ?7) GROUP BY name")
        );
        assert!(filtered_latest.sql.contains(
            "WHERE exp_id = ?1 AND name IN (?2, ?3, ?4, ?5, ?6, ?7) AND is_anomaly = 1 GROUP BY name"
        ));
        assert_eq!(
            filtered_latest.bound_values,
            vec![
                Value::Text("exp_filtered_anchor_plan".to_owned()),
                Value::Text("Train/Loss".to_owned()),
                Value::Text("train/loss".to_owned()),
                Value::Text("Val/Acc@1".to_owned()),
                Value::Text("val/acc@1".to_owned()),
                Value::Text("O'Reilly/metric".to_owned()),
                Value::Text("o'reilly/metric".to_owned()),
            ]
        );

        let unfiltered_earliest = build_earliest_series_sql_plan(&exp_id, None);
        assert!(unfiltered_earliest.sql.contains("MIN(metric_id)"));
        assert!(
            unfiltered_earliest
                .sql
                .contains("ORDER BY m.metric_id ASC;")
        );
        assert_eq!(
            unfiltered_earliest.bound_values,
            vec![Value::Text("exp_filtered_anchor_plan".to_owned())]
        );

        let filtered_earliest = build_earliest_series_sql_plan(&exp_id, Some(&expanded));
        assert!(!filtered_earliest.sql.contains("Train/Loss"));
        assert!(!filtered_earliest.sql.contains("O'Reilly"));
        assert!(
            filtered_earliest
                .sql
                .contains("WHERE exp_id = ?1 AND name IN (?2, ?3, ?4, ?5, ?6, ?7) GROUP BY name")
        );
        assert!(filtered_earliest.sql.contains("ORDER BY m.metric_id ASC;"));
        assert_eq!(filtered_earliest.bound_values, filtered_latest.bound_values);

        let store = SqliteExperimentStore::open_in_memory()?;
        let conn = store.lock_conn()?;
        for (label, plan) in [
            ("filtered_latest_and_anomalies", filtered_latest),
            ("unfiltered_earliest", unfiltered_earliest),
            ("filtered_earliest", filtered_earliest),
        ] {
            let explain_sql = format!("EXPLAIN QUERY PLAN {}", plan.sql);
            let mut stmt = conn.prepare(&explain_sql)?;
            let mut rows = stmt.query(params_from_iter(plan.bound_values.iter()))?;
            let mut details = Vec::new();
            while let Some(row) = rows.next()? {
                let detail: String = row.get(3)?;
                details.push(detail);
            }
            let combined = details.join(" | ");
            assert!(
                combined.contains("idx_metrics_exp_name_step"),
                "expected {label} to use idx_metrics_exp_name_step, got: {combined}"
            );
            assert!(
                !combined.contains("SCAN metrics"),
                "expected {label} to avoid full table scan, got: {combined}"
            );
        }
        Ok(())
    }

    #[test]
    fn filtered_retention_and_long_run_trajectory_anchors_work_end_to_end()
    -> Result<(), Box<dyn Error>> {
        use std::collections::BTreeMap;

        use siftrun_core::{
            CONFIG_SCHEMA_VERSION, ExecTargetSpec, ExperimentId, ExperimentStore, ExtractedMetric,
            MAX_LOG_LIMIT, MetricQuery, MetricSpecialValue, NewExperiment, WorkspaceId,
            WorkspaceRecord,
        };

        let store = SqliteExperimentStore::open_in_memory()?;
        let ws = WorkspaceRecord {
            workspace_id: WorkspaceId::new("ws_c14_traj")?,
            root_path: "/workspace/c14".to_owned(),
            config_version: CONFIG_SCHEMA_VERSION,
            created_at_ms: 1000,
            updated_at_ms: 1000,
        };
        store.ensure_workspace(&ws)?;

        let exp = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new("exp_5000_traj")?,
            workspace_id: ws.workspace_id.clone(),
            name: "long-run-5000".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 600,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 1000,
        })?;

        let mut batch = Vec::with_capacity(5003);
        for step in 1..=5000i64 {
            let epoch = Some((step - 1) / 1000 + 1);
            batch.push(ExtractedMetric::from_f64(
                "train/loss",
                Some(step),
                epoch,
                2.5 - (step as f64) * 0.0004,
                None,
                false,
            ));
            if step == 100 {
                batch.push(ExtractedMetric::from_f64(
                    "val/acc@1",
                    Some(100),
                    epoch,
                    64.25,
                    Some("%".to_owned()),
                    false,
                ));
            }
            if step == 500 {
                batch.push(ExtractedMetric::from_f64(
                    "val/acc@1",
                    Some(500),
                    epoch,
                    89.5,
                    Some("%".to_owned()),
                    false,
                ));
            }
            if step == 250 {
                batch.push(ExtractedMetric::from_f64(
                    "grad_norm",
                    Some(250),
                    epoch,
                    f64::NAN,
                    None,
                    false,
                ));
            }
        }
        store.record_metrics(&exp.exp_id, 1, 2000, &batch)?;

        let filt_20 = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id.clone(),
            names: Some(vec!["train/loss".to_owned(), "val/acc@1".to_owned()]),
            limit: 20,
        })?;
        assert_eq!(filt_20.len(), 20);
        assert!(
            filt_20
                .windows(2)
                .all(|pair| pair[0].metric_id < pair[1].metric_id)
        );
        assert!(
            filt_20
                .iter()
                .any(|m| m.name == "val/acc@1" && m.step == Some(500) && m.value_f64 == Some(89.5))
        );
        assert!(
            filt_20
                .iter()
                .any(|m| m.name == "train/loss" && m.step == Some(5000))
        );
        assert!(!filt_20.iter().any(|m| m.name == "grad_norm"));
        assert!(
            !filt_20
                .iter()
                .any(|m| m.name == "train/loss" && m.step == Some(1))
        );

        let filt_20_mixed_case = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id.clone(),
            names: Some(vec!["Train/Loss".to_owned(), "Val/Acc@1".to_owned()]),
            limit: 20,
        })?;
        assert_eq!(filt_20_mixed_case, filt_20);

        let filt_20_with_anom = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id.clone(),
            names: Some(vec!["train/loss".to_owned(), "grad_norm".to_owned()]),
            limit: 20,
        })?;
        assert_eq!(filt_20_with_anom.len(), 20);
        assert!(filt_20_with_anom.iter().any(|m| {
            m.name == "grad_norm"
                && m.step == Some(250)
                && m.special_value == Some(MetricSpecialValue::Nan)
                && m.is_anomaly
        }));
        assert!(
            filt_20_with_anom
                .iter()
                .any(|m| m.name == "train/loss" && m.step == Some(5000))
        );

        let wide_unfiltered = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id.clone(),
            names: None,
            limit: 4096,
        })?;
        assert_eq!(wide_unfiltered.len(), 4096);
        assert!(
            wide_unfiltered
                .windows(2)
                .all(|pair| pair[0].metric_id < pair[1].metric_id)
        );
        assert!(
            wide_unfiltered
                .iter()
                .any(|m| m.name == "train/loss" && m.step == Some(1))
        );
        assert!(
            wide_unfiltered
                .iter()
                .any(|m| m.name == "train/loss" && m.step == Some(5000))
        );
        assert!(
            wide_unfiltered.iter().any(|m| m.name == "val/acc@1"
                && m.step == Some(100)
                && m.value_f64 == Some(64.25))
        );
        assert!(
            wide_unfiltered
                .iter()
                .any(|m| m.name == "val/acc@1" && m.step == Some(500) && m.value_f64 == Some(89.5))
        );
        assert!(
            wide_unfiltered
                .iter()
                .any(|m| m.name == "grad_norm" && m.step == Some(250) && m.is_anomaly)
        );

        let wide_filtered = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id.clone(),
            names: Some(vec!["train/loss".to_owned(), "val/acc@1".to_owned()]),
            limit: 4096,
        })?;
        assert_eq!(wide_filtered.len(), 4096);
        assert!(
            wide_filtered
                .windows(2)
                .all(|pair| pair[0].metric_id < pair[1].metric_id)
        );
        assert!(
            wide_filtered
                .iter()
                .any(|m| m.name == "train/loss" && m.step == Some(1))
        );
        assert!(
            wide_filtered
                .iter()
                .any(|m| m.name == "train/loss" && m.step == Some(5000))
        );
        assert!(
            wide_filtered
                .iter()
                .any(|m| m.name == "val/acc@1" && m.step == Some(100))
        );
        assert!(
            wide_filtered
                .iter()
                .any(|m| m.name == "val/acc@1" && m.step == Some(500))
        );
        assert!(!wide_filtered.iter().any(|m| m.name == "grad_norm"));

        let boundary_at_max = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id.clone(),
            names: Some(vec!["train/loss".to_owned()]),
            limit: MAX_LOG_LIMIT,
        })?;
        assert_eq!(boundary_at_max.len(), MAX_LOG_LIMIT as usize);
        assert_eq!(boundary_at_max[0].step, Some(4901));
        assert_eq!(boundary_at_max.last().and_then(|m| m.step), Some(5000));

        let boundary_above_max = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id,
            names: Some(vec!["train/loss".to_owned()]),
            limit: MAX_LOG_LIMIT + 1,
        })?;
        assert_eq!(boundary_above_max.len(), (MAX_LOG_LIMIT + 1) as usize);
        assert_eq!(boundary_above_max[0].step, Some(1));
        assert_eq!(boundary_above_max[1].step, Some(4901));
        assert_eq!(boundary_above_max.last().and_then(|m| m.step), Some(5000));

        let v4b_exp = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new("exp_v4b_500")?,
            workspace_id: ws.workspace_id,
            name: "v4b-500".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 600,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 1100,
        })?;
        let v4b_batch: Vec<ExtractedMetric> = (1..=500i64)
            .map(|step| {
                ExtractedMetric::from_f64(
                    "train/loss",
                    Some(step),
                    Some(1),
                    1.0 / (step as f64),
                    None,
                    false,
                )
            })
            .collect();
        store.record_metrics(&v4b_exp.exp_id, 1, 2100, &v4b_batch)?;

        let v4b_20 = store.query_metrics(&MetricQuery {
            exp_id: v4b_exp.exp_id,
            names: None,
            limit: 20,
        })?;
        assert_eq!(v4b_20.len(), 20);
        let expected_v4b: Vec<Option<i64>> = (481..=500).map(Some).collect();
        assert_eq!(
            v4b_20.iter().map(|m| m.step).collect::<Vec<_>>(),
            expected_v4b
        );
        assert!(
            v4b_20
                .windows(2)
                .all(|pair| pair[0].metric_id < pair[1].metric_id)
        );
        Ok(())
    }

    #[test]
    fn merge_retained_metrics_prioritizes_latest_and_anomalies_above_earliest_anchors()
    -> Result<(), Box<dyn Error>> {
        use std::collections::BTreeMap;

        use siftrun_core::{
            CONFIG_SCHEMA_VERSION, ExecTargetSpec, ExperimentId, ExperimentStore, ExtractedMetric,
            MAX_LOG_LIMIT, MetricQuery, NewExperiment, WorkspaceId, WorkspaceRecord,
        };

        let store = SqliteExperimentStore::open_in_memory()?;
        let ws = WorkspaceRecord {
            workspace_id: WorkspaceId::new("ws_anchor_priority")?,
            root_path: "/workspace/prio".to_owned(),
            config_version: CONFIG_SCHEMA_VERSION,
            created_at_ms: 1000,
            updated_at_ms: 1000,
        };
        store.ensure_workspace(&ws)?;

        let exp = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new("exp_120_series")?,
            workspace_id: ws.workspace_id,
            name: "many-series".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 600,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 1000,
        })?;

        let mut batch = Vec::with_capacity(240);
        for idx in 1..=120i64 {
            batch.push(ExtractedMetric::from_f64(
                format!("series_{idx:03}"),
                Some(1),
                Some(1),
                idx as f64,
                None,
                false,
            ));
        }
        for idx in 1..=120i64 {
            batch.push(ExtractedMetric::from_f64(
                format!("series_{idx:03}"),
                Some(2),
                Some(2),
                (idx as f64) + 1000.0,
                None,
                false,
            ));
        }
        store.record_metrics(&exp.exp_id, 1, 2000, &batch)?;

        let limit = MAX_LOG_LIMIT + 5;
        let capped = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id,
            names: None,
            limit,
        })?;
        assert_eq!(capped.len(), limit as usize);
        assert!(
            capped
                .windows(2)
                .all(|pair| pair[0].metric_id < pair[1].metric_id)
        );
        assert!(capped.iter().all(|m| m.step == Some(2)));
        assert_eq!(capped[0].name, "series_016");
        assert_eq!(capped.last().map(|m| m.name.as_str()), Some("series_120"));
        Ok(())
    }

    #[test]
    fn bounded_max_seq_fallback_plan_uses_exp_seq_index_without_table_scan()
    -> Result<(), Box<dyn Error>> {
        use rusqlite::params_from_iter;
        use rusqlite::types::Value;
        use siftrun_core::ExperimentId;

        use super::{FallbackSearchParams, build_fallback_sql_plan};
        use crate::fts::extract_search_terms;

        let exp_id = ExperimentId::new("exp_bounded_plan")?;
        let terms = extract_search_terms("OutOfMemory");
        let fts_keys = vec![
            (2u64, 2i64),
            (3u64, 3i64),
            (4u64, 4i64),
            (5u64, 5i64),
            (6u64, 6i64),
        ];

        let plan_head = build_fallback_sql_plan(&FallbackSearchParams {
            exp_id: &exp_id,
            stream: None,
            after_seq: None,
            max_seq: Some(6),
            terms: &terms,
            fts_keys: &fts_keys,
            limit: 5,
        })?;
        assert!(plan_head.sql.contains("WHERE exp_id = ?1 AND seq <= ?2"));
        assert!(
            plan_head
                .sql
                .contains("AND chunk_id NOT IN (?3, ?4, ?5, ?6, ?7)")
        );
        assert!(
            plan_head
                .sql
                .contains("AND instr(lower(content_text), ?8) > 0")
        );
        assert!(
            plan_head
                .sql
                .contains("ORDER BY seq ASC, chunk_id ASC LIMIT ?9;")
        );
        assert_eq!(
            plan_head.bound_values,
            vec![
                Value::Text("exp_bounded_plan".to_owned()),
                Value::Integer(6),
                Value::Integer(2),
                Value::Integer(3),
                Value::Integer(4),
                Value::Integer(5),
                Value::Integer(6),
                Value::Text("outofmemory".to_owned()),
                Value::Integer(5),
            ]
        );

        let plan_range = build_fallback_sql_plan(&FallbackSearchParams {
            exp_id: &exp_id,
            stream: None,
            after_seq: Some(1),
            max_seq: Some(6),
            terms: &terms,
            fts_keys: &fts_keys,
            limit: 5,
        })?;
        assert!(
            plan_range
                .sql
                .contains("WHERE exp_id = ?1 AND seq > ?2 AND seq <= ?3")
        );

        let plan_stream = build_fallback_sql_plan(&FallbackSearchParams {
            exp_id: &exp_id,
            stream: Some("stderr"),
            after_seq: Some(1),
            max_seq: Some(10),
            terms: &terms,
            fts_keys: &fts_keys,
            limit: 5,
        })?;
        assert!(
            plan_stream
                .sql
                .contains("WHERE exp_id = ?1 AND stream = ?2 AND seq > ?3 AND seq <= ?4")
        );

        let store = SqliteExperimentStore::open_in_memory()?;
        let conn = store.lock_conn()?;
        for (label, plan, require_exp_seq_index) in [
            ("bounded_head", plan_head, true),
            ("bounded_range", plan_range, true),
            ("bounded_stream", plan_stream, false),
        ] {
            let explain_sql = format!("EXPLAIN QUERY PLAN {}", plan.sql);
            let mut stmt = conn.prepare(&explain_sql)?;
            let mut rows = stmt.query(params_from_iter(plan.bound_values.iter()))?;
            let mut details = Vec::new();
            while let Some(row) = rows.next()? {
                let detail: String = row.get(3)?;
                details.push(detail);
            }
            let combined = details.join(" | ");
            assert!(
                !combined.contains("SCAN log_chunks"),
                "expected {label} fallback query to avoid full table scan, got: {combined}"
            );
            assert!(
                !combined.contains("TEMP B-TREE"),
                "expected {label} fallback query to avoid temp B-tree sort, got: {combined}"
            );
            if require_exp_seq_index {
                assert!(
                    combined.contains("idx_log_chunks_exp_seq"),
                    "expected {label} fallback query to use idx_log_chunks_exp_seq, got: {combined}"
                );
            } else {
                assert!(
                    combined.contains("USING INDEX"),
                    "expected {label} fallback query to use an index, got: {combined}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn early_camelcase_chunk_is_not_skipped_when_fts_fills_limit_and_paginates_cleanly()
    -> Result<(), Box<dyn Error>> {
        use std::collections::{BTreeMap, HashSet};

        use siftrun_core::{
            CONFIG_SCHEMA_VERSION, ExecTargetSpec, ExperimentId, ExperimentStore, LogStream,
            NewExperiment, NewLogChunk, WorkspaceId, WorkspaceRecord,
        };

        let store = SqliteExperimentStore::open_in_memory()?;
        let ws = WorkspaceRecord {
            workspace_id: WorkspaceId::new("ws_early_camel")?,
            root_path: "/workspace/early_camel".to_owned(),
            config_version: CONFIG_SCHEMA_VERSION,
            created_at_ms: 1000,
            updated_at_ms: 1000,
        };
        store.ensure_workspace(&ws)?;

        let exp = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new("exp_early_camel")?,
            workspace_id: ws.workspace_id.clone(),
            name: "early-camelcase".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 600,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 1000,
        })?;

        let early_text = "EARLY_CAMELCASE_HIT torch.cuda.OutOfMemoryError: alloc 16 GiB";
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp.exp_id.clone(),
            stream: LogStream::Stderr,
            seq: 1,
            raw_bytes: early_text.len(),
            compacted_bytes: early_text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: true,
            content_text: early_text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1001,
        })?;

        for seq in 2..=12u64 {
            let text = format!("step={seq} standalone OutOfMemory warning");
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
            vec![1, 2, 3, 4, 5]
        );
        assert!(page1[0].content_text.contains("EARLY_CAMELCASE_HIT"));

        let page2 = store.search_logs_fts(&exp.exp_id, "OutOfMemory", None, Some(5), 5)?;
        assert_eq!(
            page2.iter().map(|c| c.seq).collect::<Vec<_>>(),
            vec![6, 7, 8, 9, 10]
        );

        let page3 = store.search_logs_fts(&exp.exp_id, "OutOfMemory", None, Some(10), 5)?;
        assert_eq!(
            page3.iter().map(|c| c.seq).collect::<Vec<_>>(),
            vec![11, 12]
        );

        let page4 = store.search_logs_fts(&exp.exp_id, "OutOfMemory", None, Some(12), 5)?;
        assert!(page4.is_empty());

        let mut all_seqs = Vec::new();
        let mut seen_ids = HashSet::new();
        for chunk in page1.iter().chain(page2.iter()).chain(page3.iter()) {
            assert!(seen_ids.insert(chunk.chunk_id));
            all_seqs.push(chunk.seq);
        }
        assert_eq!(all_seqs, (1..=12u64).collect::<Vec<_>>());

        let contiguous_exp = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new("exp_contiguous_fts")?,
            workspace_id: ws.workspace_id.clone(),
            name: "contiguous-fts".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 600,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 2000,
        })?;
        for seq in 1..=8u64 {
            let text = format!("step={seq} OutOfMemory standalone");
            store.append_log_chunk(&NewLogChunk {
                exp_id: contiguous_exp.exp_id.clone(),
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
        let fast_page =
            store.search_logs_fts(&contiguous_exp.exp_id, "OutOfMemory", None, None, 5)?;
        assert_eq!(
            fast_page.iter().map(|c| c.seq).collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5]
        );

        let stream_exp = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new("exp_stream_camel")?,
            workspace_id: ws.workspace_id,
            name: "stream-camelcase".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 600,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 3000,
        })?;
        let interleaved = [
            (1u64, LogStream::Stdout, "stdout heartbeat 1", false),
            (
                2u64,
                LogStream::Stderr,
                "EARLY_STDERR_CAMELCASE torch.cuda.OutOfMemoryError",
                true,
            ),
            (3u64, LogStream::Stdout, "stdout OutOfMemory notice", false),
            (4u64, LogStream::Stderr, "stderr OutOfMemory hit 4", true),
            (5u64, LogStream::Stdout, "stdout heartbeat 5", false),
            (6u64, LogStream::Stderr, "stderr OutOfMemory hit 6", true),
            (7u64, LogStream::Stdout, "stdout heartbeat 7", false),
            (8u64, LogStream::Stderr, "stderr OutOfMemory hit 8", true),
            (9u64, LogStream::Stderr, "stderr OutOfMemory hit 9", true),
            (10u64, LogStream::Stderr, "stderr OutOfMemory hit 10", true),
            (11u64, LogStream::Stderr, "stderr OutOfMemory hit 11", true),
        ];
        for (seq, stream, text, has_fatal_trace) in interleaved {
            store.append_log_chunk(&NewLogChunk {
                exp_id: stream_exp.exp_id.clone(),
                stream,
                seq,
                raw_bytes: text.len(),
                compacted_bytes: text.len(),
                raw_line_count: 1,
                compacted_line_count: 1,
                has_fatal_trace,
                content_text: text.to_owned(),
                artifact_ref: None,
                created_at_ms: 3000 + seq as i64,
            })?;
        }

        let stderr_page1 = store.search_logs_fts(
            &stream_exp.exp_id,
            "OutOfMemory",
            Some(LogStream::Stderr),
            None,
            5,
        )?;
        assert_eq!(
            stderr_page1.iter().map(|c| c.seq).collect::<Vec<_>>(),
            vec![2, 4, 6, 8, 9]
        );
        assert!(stderr_page1.iter().all(|c| c.stream == LogStream::Stderr));
        assert!(
            stderr_page1[0]
                .content_text
                .contains("EARLY_STDERR_CAMELCASE")
        );

        let stderr_page2 = store.search_logs_fts(
            &stream_exp.exp_id,
            "OutOfMemory",
            Some(LogStream::Stderr),
            Some(9),
            5,
        )?;
        assert_eq!(
            stderr_page2.iter().map(|c| c.seq).collect::<Vec<_>>(),
            vec![10, 11]
        );
        assert!(stderr_page2.iter().all(|c| c.stream == LogStream::Stderr));
        Ok(())
    }

    #[test]
    fn trimmed_metric_query_names_expand_filter_skip_blanks_and_use_index()
    -> Result<(), Box<dyn Error>> {
        use std::collections::BTreeMap;

        use rusqlite::params_from_iter;
        use rusqlite::types::Value;
        use siftrun_core::{
            CONFIG_SCHEMA_VERSION, ExecTargetSpec, ExperimentId, ExperimentStore, ExtractedMetric,
            MetricQuery, NewExperiment, SQLITE_SCHEMA_VERSION, WorkspaceId, WorkspaceRecord,
        };

        use super::{
            build_earliest_series_sql_plan, build_latest_series_and_anomalies_sql_plan,
            build_metrics_sql_plan, expand_metric_query_names,
        };

        assert_eq!(
            expand_metric_query_names(&[
                "   ".to_owned(),
                "  Train/Loss ".to_owned(),
                "\t".to_owned(),
                " Val/Acc@1 ".to_owned(),
                "".to_owned(),
                "train/loss".to_owned(),
                "\tTrain/Loss\r\n".to_owned(),
            ]),
            vec![
                "Train/Loss".to_owned(),
                "train/loss".to_owned(),
                "Val/Acc@1".to_owned(),
                "val/acc@1".to_owned(),
            ]
        );
        assert!(
            expand_metric_query_names(&["   ".to_owned(), "\t".to_owned(), "".to_owned()])
                .is_empty()
        );

        let exp_id = ExperimentId::new("exp_trimmed_plan")?;
        let padded_names = vec!["  Train/Loss ".to_owned(), " Val/Acc@1 ".to_owned()];
        let expanded = expand_metric_query_names(&padded_names);
        let main_plan = build_metrics_sql_plan(&MetricQuery {
            exp_id: exp_id.clone(),
            names: Some(padded_names.clone()),
            limit: 20,
        });
        assert!(
            main_plan
                .sql
                .contains("AND name IN (?2, ?3, ?4, ?5) ORDER BY metric_id DESC LIMIT ?6;")
        );
        assert_eq!(
            main_plan.bound_values,
            vec![
                Value::Text("exp_trimmed_plan".to_owned()),
                Value::Text("Train/Loss".to_owned()),
                Value::Text("train/loss".to_owned()),
                Value::Text("Val/Acc@1".to_owned()),
                Value::Text("val/acc@1".to_owned()),
                Value::Integer(20),
            ]
        );

        let latest_plan = build_latest_series_and_anomalies_sql_plan(&exp_id, Some(&expanded));
        let earliest_plan = build_earliest_series_sql_plan(&exp_id, Some(&expanded));

        let store = SqliteExperimentStore::open_in_memory()?;
        {
            let conn = store.lock_conn()?;
            for (label, plan) in [
                ("trimmed_main", main_plan),
                ("trimmed_latest", latest_plan),
                ("trimmed_earliest", earliest_plan),
            ] {
                let explain_sql = format!("EXPLAIN QUERY PLAN {}", plan.sql);
                let mut stmt = conn.prepare(&explain_sql)?;
                let mut rows = stmt.query(params_from_iter(plan.bound_values.iter()))?;
                let mut details = Vec::new();
                while let Some(row) = rows.next()? {
                    let detail: String = row.get(3)?;
                    details.push(detail);
                }
                let combined = details.join(" | ");
                assert!(
                    combined.contains("idx_metrics_exp_name_step"),
                    "expected {label} to use idx_metrics_exp_name_step, got: {combined}"
                );
                assert!(
                    !combined.contains("SCAN metrics"),
                    "expected {label} to avoid full table scan, got: {combined}"
                );
            }
        }

        let ws = WorkspaceRecord {
            workspace_id: WorkspaceId::new("ws_trimmed_names")?,
            root_path: "/workspace/trimmed".to_owned(),
            config_version: CONFIG_SCHEMA_VERSION,
            created_at_ms: 1000,
            updated_at_ms: 1000,
        };
        store.ensure_workspace(&ws)?;
        let exp = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new("exp_trimmed_5000")?,
            workspace_id: ws.workspace_id,
            name: "trimmed-5000".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 600,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 1000,
        })?;

        let mut batch = Vec::with_capacity(5003);
        for step in 1..=5000i64 {
            let epoch = Some((step - 1) / 1000 + 1);
            batch.push(ExtractedMetric::from_f64(
                "train/loss",
                Some(step),
                epoch,
                2.0 - (step as f64) * 0.0003,
                None,
                false,
            ));
            if step == 100 {
                batch.push(ExtractedMetric::from_f64(
                    "val/acc@1",
                    Some(100),
                    epoch,
                    68.5,
                    Some("%".to_owned()),
                    false,
                ));
            }
            if step == 500 {
                batch.push(ExtractedMetric::from_f64(
                    "val/acc@1",
                    Some(500),
                    epoch,
                    90.25,
                    Some("%".to_owned()),
                    false,
                ));
            }
            if step == 250 {
                batch.push(ExtractedMetric::from_f64(
                    "grad_norm",
                    Some(250),
                    epoch,
                    f64::NAN,
                    None,
                    false,
                ));
            }
        }
        store.record_metrics(&exp.exp_id, 1, 2000, &batch)?;

        let blank_only = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id.clone(),
            names: Some(vec!["   ".to_owned(), "\t".to_owned(), "".to_owned()]),
            limit: 20,
        })?;
        assert!(blank_only.is_empty());

        let mixed_valid_and_blank = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id.clone(),
            names: Some(vec![
                "  ".to_owned(),
                " Train/Loss ".to_owned(),
                "".to_owned(),
            ]),
            limit: 5,
        })?;
        assert_eq!(mixed_valid_and_blank.len(), 5);
        assert!(mixed_valid_and_blank.iter().all(|m| m.name == "train/loss"));
        assert_eq!(
            mixed_valid_and_blank
                .iter()
                .map(|m| m.step)
                .collect::<Vec<_>>(),
            vec![Some(4996), Some(4997), Some(4998), Some(4999), Some(5000)]
        );

        let padded_20 = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id.clone(),
            names: Some(padded_names.clone()),
            limit: 20,
        })?;
        assert_eq!(padded_20.len(), 20);
        assert!(
            padded_20
                .windows(2)
                .all(|pair| pair[0].metric_id < pair[1].metric_id)
        );
        assert!(
            padded_20.iter().any(|m| m.name == "val/acc@1"
                && m.step == Some(500)
                && m.value_f64 == Some(90.25))
        );
        assert!(
            padded_20
                .iter()
                .any(|m| m.name == "train/loss" && m.step == Some(5000))
        );
        assert!(!padded_20.iter().any(|m| m.name == "grad_norm"));

        let padded_4096 = store.query_metrics(&MetricQuery {
            exp_id: exp.exp_id,
            names: Some(padded_names),
            limit: 4096,
        })?;
        assert_eq!(padded_4096.len(), 4096);
        assert!(
            padded_4096
                .windows(2)
                .all(|pair| pair[0].metric_id < pair[1].metric_id)
        );
        assert!(
            padded_4096
                .iter()
                .any(|m| m.name == "train/loss" && m.step == Some(1))
        );
        assert!(
            padded_4096
                .iter()
                .any(|m| m.name == "train/loss" && m.step == Some(5000))
        );
        assert!(
            padded_4096
                .iter()
                .any(|m| m.name == "val/acc@1" && m.step == Some(100) && m.value_f64 == Some(68.5))
        );
        assert!(
            padded_4096.iter().any(|m| m.name == "val/acc@1"
                && m.step == Some(500)
                && m.value_f64 == Some(90.25))
        );
        assert!(!padded_4096.iter().any(|m| m.name == "grad_norm"));
        assert_eq!(store.schema_version()?, SQLITE_SCHEMA_VERSION);
        Ok(())
    }

    #[test]
    fn fts_sql_plan_pushes_ascii_symbol_filters_and_uses_fts5_virtual_table_index()
    -> Result<(), Box<dyn Error>> {
        use rusqlite::params_from_iter;
        use rusqlite::types::Value;
        use siftrun_core::ExperimentId;

        use super::{FtsSearchParams, MAX_SQL_ASCII_TERM_PREDICATES, build_fts_sql_plan};
        use crate::fts::{extract_search_terms, format_fts5_query};

        let exp_id = ExperimentId::new("exp_fts_sym_plan")?;

        let plain_terms = extract_search_terms("NCCL timeout");
        let plain_escaped =
            format_fts5_query(&plain_terms).ok_or("expected non-empty plain fts query")?;
        let plain_plan = build_fts_sql_plan(&FtsSearchParams {
            escaped_query: &plain_escaped,
            exp_id: &exp_id,
            stream: None,
            after_seq: None,
            terms: &plain_terms,
            limit: 5,
        });
        assert!(plain_plan.rust_ascii_exact_terms.is_empty());
        assert!(plain_plan.rust_unicode_exact_terms.is_empty());
        assert!(!plain_plan.sql.contains("instr("));
        assert!(
            plain_plan
                .sql
                .contains("ORDER BY c.seq ASC, c.chunk_id ASC LIMIT ?5;")
        );
        assert_eq!(
            plain_plan.bound_values,
            vec![
                Value::Text("\"NCCL\" AND \"timeout\"".to_owned()),
                Value::Text("exp_fts_sym_plan".to_owned()),
                Value::Null,
                Value::Null,
                Value::Integer(5),
            ]
        );

        let cpp_terms = extract_search_terms("C++ lr=1e-4");
        let cpp_escaped =
            format_fts5_query(&cpp_terms).ok_or("expected non-empty cpp fts query")?;
        let cpp_plan = build_fts_sql_plan(&FtsSearchParams {
            escaped_query: &cpp_escaped,
            exp_id: &exp_id,
            stream: Some("stderr"),
            after_seq: Some(2),
            terms: &cpp_terms,
            limit: 5,
        });
        assert!(cpp_plan.rust_ascii_exact_terms.is_empty());
        assert!(cpp_plan.rust_unicode_exact_terms.is_empty());
        assert!(
            cpp_plan
                .sql
                .contains("AND instr(lower(c.content_text), ?5) > 0")
        );
        assert!(
            cpp_plan
                .sql
                .contains("AND instr(lower(c.content_text), ?6) > 0")
        );
        assert!(
            cpp_plan
                .sql
                .contains("ORDER BY c.seq ASC, c.chunk_id ASC LIMIT ?7;")
        );
        assert!(!cpp_plan.sql.contains("c++"));
        assert!(!cpp_plan.sql.contains("lr=1e-4"));
        assert_eq!(
            cpp_plan.bound_values,
            vec![
                Value::Text("\"C++\" AND \"lr=1e-4\"".to_owned()),
                Value::Text("exp_fts_sym_plan".to_owned()),
                Value::Text("stderr".to_owned()),
                Value::Integer(2),
                Value::Text("lr=1e-4".to_owned()),
                Value::Text("c++".to_owned()),
                Value::Integer(5),
            ]
        );

        let unicode_terms = extract_search_terms("C++ 精度=99%");
        let unicode_escaped =
            format_fts5_query(&unicode_terms).ok_or("expected non-empty unicode fts query")?;
        let unicode_plan = build_fts_sql_plan(&FtsSearchParams {
            escaped_query: &unicode_escaped,
            exp_id: &exp_id,
            stream: None,
            after_seq: None,
            terms: &unicode_terms,
            limit: 5,
        });
        assert!(unicode_plan.rust_ascii_exact_terms.is_empty());
        assert_eq!(
            unicode_plan.rust_unicode_exact_terms,
            vec!["精度=99%".to_owned()]
        );
        assert!(
            unicode_plan
                .sql
                .contains("AND instr(lower(c.content_text), ?5) > 0")
        );
        assert!(!unicode_plan.sql.contains("LIMIT"));
        assert!(!unicode_plan.sql.contains("精度=99%"));

        let overflow_query: String = (0..(MAX_SQL_ASCII_TERM_PREDICATES + 4))
            .map(|idx| format!("k{idx}=1"))
            .collect::<Vec<_>>()
            .join(" ");
        let overflow_terms = extract_search_terms(&overflow_query);
        let overflow_escaped =
            format_fts5_query(&overflow_terms).ok_or("expected non-empty overflow fts query")?;
        let overflow_plan = build_fts_sql_plan(&FtsSearchParams {
            escaped_query: &overflow_escaped,
            exp_id: &exp_id,
            stream: None,
            after_seq: None,
            terms: &overflow_terms,
            limit: 5,
        });
        assert_eq!(overflow_plan.rust_ascii_exact_terms.len(), 4);
        assert!(!overflow_plan.sql.contains("LIMIT"));

        let store = SqliteExperimentStore::open_in_memory()?;
        let conn = store.lock_conn()?;
        for (label, plan) in [
            ("plain_fts", plain_plan),
            ("cpp_symbol_fts", cpp_plan),
            ("unicode_symbol_fts", unicode_plan),
        ] {
            let explain_sql = format!("EXPLAIN QUERY PLAN {}", plan.sql);
            let mut stmt = conn.prepare(&explain_sql)?;
            let mut rows = stmt.query(params_from_iter(plan.bound_values.iter()))?;
            let mut details = Vec::new();
            while let Some(row) = rows.next()? {
                let detail: String = row.get(3)?;
                details.push(detail);
            }
            let combined = details.join(" | ");
            assert!(
                combined.contains("log_chunks_fts") && combined.contains("VIRTUAL TABLE INDEX"),
                "expected {label} to drive join from log_chunks_fts virtual table index, got: {combined}"
            );
            assert!(
                combined.contains("INTEGER PRIMARY KEY"),
                "expected {label} to probe log_chunks by INTEGER PRIMARY KEY, got: {combined}"
            );
            assert!(
                details
                    .iter()
                    .all(|d| !d.contains("SCAN c") && !d.contains("SCAN log_chunks ")),
                "expected {label} to avoid full scan of log_chunks, got: {combined}"
            );
        }
        Ok(())
    }

    #[test]
    fn fts_sql_plan_pushes_quoted_phrase_filters_and_uses_fts5_virtual_table_index()
    -> Result<(), Box<dyn Error>> {
        use rusqlite::params_from_iter;
        use rusqlite::types::Value;
        use siftrun_core::ExperimentId;

        use super::{FtsSearchParams, MAX_SQL_ASCII_TERM_PREDICATES, build_fts_sql_plan};
        use crate::fts::{extract_search_terms, format_fts5_query};

        let exp_id = ExperimentId::new("exp_fts_phrase_plan")?;

        let single_word_terms = extract_search_terms("NCCL");
        let single_word_escaped =
            format_fts5_query(&single_word_terms).ok_or("expected non-empty single word query")?;
        let single_word_plan = build_fts_sql_plan(&FtsSearchParams {
            escaped_query: &single_word_escaped,
            exp_id: &exp_id,
            stream: None,
            after_seq: None,
            terms: &single_word_terms,
            limit: 3,
        });
        assert!(single_word_plan.rust_ascii_exact_terms.is_empty());
        assert!(single_word_plan.rust_unicode_exact_terms.is_empty());
        assert!(!single_word_plan.sql.contains("instr("));
        assert!(
            single_word_plan
                .sql
                .contains("ORDER BY c.seq ASC, c.chunk_id ASC LIMIT ?5;")
        );

        let phrase_terms = extract_search_terms("\"out of memory\"");
        let phrase_escaped =
            format_fts5_query(&phrase_terms).ok_or("expected non-empty quoted phrase query")?;
        let phrase_plan = build_fts_sql_plan(&FtsSearchParams {
            escaped_query: &phrase_escaped,
            exp_id: &exp_id,
            stream: None,
            after_seq: None,
            terms: &phrase_terms,
            limit: 3,
        });
        assert!(phrase_plan.rust_ascii_exact_terms.is_empty());
        assert!(phrase_plan.rust_unicode_exact_terms.is_empty());
        assert!(
            phrase_plan
                .sql
                .contains("AND instr(lower(c.content_text), ?5) > 0")
        );
        assert!(
            phrase_plan
                .sql
                .contains("ORDER BY c.seq ASC, c.chunk_id ASC LIMIT ?6;")
        );
        assert!(!phrase_plan.sql.contains("out of memory"));
        assert_eq!(
            phrase_plan.bound_values,
            vec![
                Value::Text("\"out of memory\"".to_owned()),
                Value::Text("exp_fts_phrase_plan".to_owned()),
                Value::Null,
                Value::Null,
                Value::Text("out of memory".to_owned()),
                Value::Integer(3),
            ]
        );

        let unicode_phrase_terms = extract_search_terms("\"模型 精度\"");
        let unicode_phrase_escaped = format_fts5_query(&unicode_phrase_terms)
            .ok_or("expected non-empty unicode phrase query")?;
        let unicode_phrase_plan = build_fts_sql_plan(&FtsSearchParams {
            escaped_query: &unicode_phrase_escaped,
            exp_id: &exp_id,
            stream: None,
            after_seq: None,
            terms: &unicode_phrase_terms,
            limit: 2,
        });
        assert!(unicode_phrase_plan.rust_ascii_exact_terms.is_empty());
        assert_eq!(
            unicode_phrase_plan.rust_unicode_exact_terms,
            vec!["模型 精度".to_owned()]
        );
        assert!(!unicode_phrase_plan.sql.contains("instr("));
        assert!(!unicode_phrase_plan.sql.contains("LIMIT"));
        assert!(!unicode_phrase_plan.sql.contains("模型 精度"));

        let overflow_query: String = (0..(MAX_SQL_ASCII_TERM_PREDICATES + 3))
            .map(|idx| format!("\"phrase {idx}\""))
            .collect::<Vec<_>>()
            .join(" ");
        let overflow_terms = extract_search_terms(&overflow_query);
        let overflow_escaped =
            format_fts5_query(&overflow_terms).ok_or("expected non-empty overflow phrase query")?;
        let overflow_plan = build_fts_sql_plan(&FtsSearchParams {
            escaped_query: &overflow_escaped,
            exp_id: &exp_id,
            stream: None,
            after_seq: None,
            terms: &overflow_terms,
            limit: 3,
        });
        assert_eq!(overflow_plan.rust_ascii_exact_terms.len(), 3);
        assert!(!overflow_plan.sql.contains("LIMIT"));

        let store = SqliteExperimentStore::open_in_memory()?;
        let conn = store.lock_conn()?;
        for (label, plan) in [
            ("single_word_fts", single_word_plan),
            ("ascii_quoted_phrase_fts", phrase_plan),
            ("unicode_quoted_phrase_fts", unicode_phrase_plan),
        ] {
            let explain_sql = format!("EXPLAIN QUERY PLAN {}", plan.sql);
            let mut stmt = conn.prepare(&explain_sql)?;
            let mut rows = stmt.query(params_from_iter(plan.bound_values.iter()))?;
            let mut details = Vec::new();
            while let Some(row) = rows.next()? {
                let detail: String = row.get(3)?;
                details.push(detail);
            }
            let combined = details.join(" | ");
            assert!(
                combined.contains("log_chunks_fts") && combined.contains("VIRTUAL TABLE INDEX"),
                "expected {label} to drive join from log_chunks_fts virtual table index, got: {combined}"
            );
            assert!(
                combined.contains("INTEGER PRIMARY KEY"),
                "expected {label} to probe log_chunks by INTEGER PRIMARY KEY, got: {combined}"
            );
            assert!(
                details.iter().all(|d| !d.contains("SCAN c")
                    && !d.contains("SCAN log_chunks ")
                    && d != "SCAN log_chunks"),
                "expected {label} to avoid full scan of log_chunks, got: {combined}"
            );
        }
        Ok(())
    }

    #[test]
    fn quoted_phrase_search_skips_hyphenated_decoys_before_limit() -> Result<(), Box<dyn Error>> {
        use std::collections::BTreeMap;

        use siftrun_core::{
            CONFIG_SCHEMA_VERSION, ExecTargetSpec, ExperimentId, ExperimentStore, LogStream,
            NewExperiment, NewLogChunk, SQLITE_SCHEMA_VERSION, WorkspaceId, WorkspaceRecord,
        };

        let store = SqliteExperimentStore::open_in_memory()?;
        let ws = WorkspaceRecord {
            workspace_id: WorkspaceId::new("ws_c26_phrase_unit")?,
            root_path: "/workspace/c26_phrase_unit".to_owned(),
            config_version: CONFIG_SCHEMA_VERSION,
            created_at_ms: 1000,
            updated_at_ms: 1000,
        };
        store.ensure_workspace(&ws)?;
        let exp = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new("exp_c26_phrase_unit")?,
            workspace_id: ws.workspace_id,
            name: "c26-phrase-unit".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 600,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 1000,
        })?;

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
}
