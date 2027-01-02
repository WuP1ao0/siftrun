use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::path::PathBuf;
use std::pin::{Pin, pin};
use std::process::Stdio;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::Poll;
use std::time::{Duration, Instant};

use siftrun_core::{
    AUDIT_SUMMARY_SCHEMA_VERSION, ArtifactEntry, AuditFinding, AuditRequest, AuditSeverity,
    AuditSummary, AuditVerdict, CancelToken, Clock, CommandExecutor, CompressionStats, CoreError,
    EarlyStopGuard, ExecOutcome, ExecRequest, ExecTargetKind, ExecTermination, ExperimentBrief,
    ExperimentEventRecord, ExperimentId, ExperimentRecord, ExperimentStatus, ExperimentStore,
    ExtractedMetric, GpuPolicy, LogChunkRecord, LogProcessor, LogStream, LogStreamSink,
    MAX_LOG_LIMIT, MetricQuery, MetricRecord, NewExperiment, NewLogChunk, PaperAuditor,
    ProcessedLogChunk, ReproBookmark, RunLineage, StatusCounts, StatusTransition, WorkspaceId,
    WorkspaceRecord,
};
use tokio::io::AsyncReadExt;

const MAX_PHASE_A_ITEM_LIMIT: u32 = 512;
use tokio::sync::Notify;

use crate::summary::{ParsedSearchTerm, line_matches_parsed_term, parse_structured_search_terms};

fn chunk_matches_structured_term(lower: &str, term: &ParsedSearchTerm) -> bool {
    if term.text.is_empty() {
        return false;
    }
    let has_symbol = term
        .text
        .chars()
        .any(|ch| !ch.is_alphanumeric() && !ch.is_whitespace());
    let has_whitespace = term.text.chars().any(char::is_whitespace);
    if term.quoted || has_symbol || has_whitespace {
        lower.contains(term.text.as_str())
    } else {
        line_matches_parsed_term(lower, term)
    }
}

fn lock_guard<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn retain_saturated_metrics(
    items: Vec<MetricRecord>,
    max_items: usize,
    include_earliest: bool,
) -> Vec<MetricRecord> {
    let mut latest_by_name: HashMap<&str, usize> = HashMap::new();
    let mut anomaly_by_name: HashMap<&str, usize> = HashMap::new();
    let mut earliest_by_name: HashMap<&str, usize> = HashMap::new();

    for (idx, rec) in items.iter().enumerate() {
        earliest_by_name.entry(rec.name.as_str()).or_insert(idx);
        latest_by_name.insert(rec.name.as_str(), idx);
        if rec.is_anomaly {
            anomaly_by_name.insert(rec.name.as_str(), idx);
        }
    }

    let mut required_indices: Vec<usize> = latest_by_name
        .into_values()
        .chain(anomaly_by_name.into_values())
        .collect();
    required_indices.sort_unstable_by(|a, b| b.cmp(a));
    required_indices.dedup();

    let earliest_indices: Vec<usize> = if include_earliest {
        let mut indices: Vec<usize> = earliest_by_name.into_values().collect();
        indices.sort_unstable_by(|a, b| b.cmp(a));
        indices
    } else {
        Vec::new()
    };

    let mut selected_indices: Vec<usize> = Vec::with_capacity(max_items);
    let mut included: HashSet<usize> = HashSet::with_capacity(max_items);

    for idx in required_indices {
        if selected_indices.len() >= max_items {
            break;
        }
        if included.insert(idx) {
            selected_indices.push(idx);
        }
    }

    for idx in earliest_indices {
        if selected_indices.len() >= max_items {
            break;
        }
        if included.insert(idx) {
            selected_indices.push(idx);
        }
    }

    for idx in (0..items.len()).rev() {
        if selected_indices.len() >= max_items {
            break;
        }
        if included.insert(idx) {
            selected_indices.push(idx);
        }
    }

    selected_indices.sort_unstable();
    let selected_set: HashSet<usize> = selected_indices.into_iter().collect();
    let mut out = Vec::with_capacity(selected_set.len());
    for (idx, rec) in items.into_iter().enumerate() {
        if selected_set.contains(&idx) {
            out.push(rec);
        }
    }
    out
}

pub(crate) struct FakeClock {
    now_ms: AtomicI64,
}

impl FakeClock {
    pub(crate) fn new(start_ms: i64) -> Self {
        Self {
            now_ms: AtomicI64::new(start_ms),
        }
    }

    pub(crate) fn advance(&self, delta_ms: i64) {
        self.now_ms.fetch_add(delta_ms, Ordering::Relaxed);
    }
}

impl Clock for FakeClock {
    fn now_epoch_ms(&self) -> i64 {
        self.now_ms.load(Ordering::Relaxed)
    }
}

pub(crate) struct PassingAuditorStub {
    calls: AtomicU64,
}

impl PassingAuditorStub {
    pub(crate) fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
        }
    }

    pub(crate) fn call_count(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
}

impl PaperAuditor for PassingAuditorStub {
    fn auditor_id(&self) -> &'static str {
        "passing_stub"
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
            Ok(AuditSummary {
                schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
                auditor_id: "passing_stub".to_owned(),
                auditor_version: Some("1.0.0".to_owned()),
                verdict: AuditVerdict::Pass,
                findings_total: 0,
                findings: Vec::new(),
                degraded_reason: None,
                duration_ms: 4,
            })
        })
    }
}

pub(crate) struct WarningAuditorStub {
    findings_count: u32,
}

impl WarningAuditorStub {
    pub(crate) fn new(findings_count: u32) -> Self {
        Self { findings_count }
    }
}

impl PaperAuditor for WarningAuditorStub {
    fn auditor_id(&self) -> &'static str {
        "warning_stub"
    }

    fn is_available(&self) -> bool {
        true
    }

    fn audit<'a>(
        &'a self,
        _request: &'a AuditRequest,
    ) -> Pin<Box<dyn Future<Output = Result<AuditSummary, CoreError>> + Send + 'a>> {
        let count = self.findings_count;
        Box::pin(async move {
            let mut findings = Vec::new();
            for idx in 0..count {
                let severity = match idx % 3 {
                    0 => AuditSeverity::Info,
                    1 => AuditSeverity::Warning,
                    _ => AuditSeverity::Critical,
                };
                findings.push(AuditFinding {
                    rule_id: format!("WARN_{idx:03}"),
                    severity,
                    location: Some(format!("paper/section_{idx}.tex:12")),
                    summary: format!(
                        "potential metric discrepancy in experiment table row {idx} with detailed context"
                    ),
                });
            }
            Ok(AuditSummary {
                schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
                auditor_id: "warning_stub".to_owned(),
                auditor_version: Some("1.0.0".to_owned()),
                verdict: AuditVerdict::Warn,
                findings_total: count,
                findings,
                degraded_reason: None,
                duration_ms: 15,
            })
        })
    }
}

pub(crate) struct UnavailableAuditorStub {
    reason: String,
}

impl UnavailableAuditorStub {
    pub(crate) fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl PaperAuditor for UnavailableAuditorStub {
    fn auditor_id(&self) -> &'static str {
        "unavailable_stub"
    }

    fn is_available(&self) -> bool {
        false
    }

    fn audit<'a>(
        &'a self,
        _request: &'a AuditRequest,
    ) -> Pin<Box<dyn Future<Output = Result<AuditSummary, CoreError>> + Send + 'a>> {
        let reason = self.reason.clone();
        Box::pin(async move { Ok(AuditSummary::unavailable("unavailable_stub", reason, 1)) })
    }
}

pub(crate) struct SlowTimeoutAuditorStub {
    delay: Duration,
}

impl SlowTimeoutAuditorStub {
    pub(crate) fn new(delay: Duration) -> Self {
        Self { delay }
    }
}

impl PaperAuditor for SlowTimeoutAuditorStub {
    fn auditor_id(&self) -> &'static str {
        "slow_timeout_stub"
    }

    fn is_available(&self) -> bool {
        true
    }

    fn audit<'a>(
        &'a self,
        _request: &'a AuditRequest,
    ) -> Pin<Box<dyn Future<Output = Result<AuditSummary, CoreError>> + Send + 'a>> {
        let delay = self.delay;
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            Ok(AuditSummary {
                schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
                auditor_id: "slow_timeout_stub".to_owned(),
                auditor_version: Some("1.0.0".to_owned()),
                verdict: AuditVerdict::Pass,
                findings_total: 0,
                findings: Vec::new(),
                degraded_reason: None,
                duration_ms: u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
            })
        })
    }
}

#[derive(Clone)]
pub(crate) enum SwitchableAuditMode {
    Pass,
    Fail(String),
    Unavailable(String),
}

pub(crate) struct SwitchableAuditorStub {
    mode: Mutex<SwitchableAuditMode>,
    calls: AtomicU64,
}

impl SwitchableAuditorStub {
    pub(crate) fn new(initial: SwitchableAuditMode) -> Self {
        Self {
            mode: Mutex::new(initial),
            calls: AtomicU64::new(0),
        }
    }

    pub(crate) fn set_mode(&self, next: SwitchableAuditMode) {
        let mut guard = lock_guard(&self.mode);
        *guard = next;
    }

    pub(crate) fn call_count(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
}

impl PaperAuditor for SwitchableAuditorStub {
    fn auditor_id(&self) -> &'static str {
        "switchable_stub"
    }

    fn is_available(&self) -> bool {
        !matches!(*lock_guard(&self.mode), SwitchableAuditMode::Unavailable(_))
    }

    fn audit<'a>(
        &'a self,
        _request: &'a AuditRequest,
    ) -> Pin<Box<dyn Future<Output = Result<AuditSummary, CoreError>> + Send + 'a>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let current = lock_guard(&self.mode).clone();
        Box::pin(async move {
            let summary = match current {
                SwitchableAuditMode::Pass => AuditSummary {
                    schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
                    auditor_id: "switchable_stub".to_owned(),
                    auditor_version: Some("1.0.0".to_owned()),
                    verdict: AuditVerdict::Pass,
                    findings_total: 0,
                    findings: Vec::new(),
                    degraded_reason: None,
                    duration_ms: 3,
                },
                SwitchableAuditMode::Fail(summary_text) => AuditSummary {
                    schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
                    auditor_id: "switchable_stub".to_owned(),
                    auditor_version: Some("1.0.0".to_owned()),
                    verdict: AuditVerdict::Fail,
                    findings_total: 1,
                    findings: vec![AuditFinding {
                        rule_id: "CRIT_001".to_owned(),
                        severity: AuditSeverity::Critical,
                        location: Some("train.py:1".to_owned()),
                        summary: summary_text,
                    }],
                    degraded_reason: None,
                    duration_ms: 5,
                },
                SwitchableAuditMode::Unavailable(reason) => {
                    AuditSummary::unavailable("switchable_stub", reason, 2)
                }
            };
            Ok(summary)
        })
    }
}

#[derive(Clone)]
struct StoredRunArtifact {
    artifact_id: i64,
    exp_id: ExperimentId,
    entry: ArtifactEntry,
    recorded_at_ms: i64,
}

#[derive(Clone)]
struct StoredReproBookmark {
    bookmark_id: i64,
    bookmark: ReproBookmark,
}

#[derive(Default)]
struct StoreState {
    workspaces: HashMap<WorkspaceId, WorkspaceRecord>,
    experiments: BTreeMap<ExperimentId, ExperimentRecord>,
    idempotency_index: HashMap<(WorkspaceId, String), ExperimentId>,
    events: HashMap<ExperimentId, Vec<ExperimentEventRecord>>,
    next_event_id: i64,
    chunks: HashMap<ExperimentId, Vec<LogChunkRecord>>,
    next_chunk_id: i64,
    metrics: HashMap<ExperimentId, Vec<MetricRecord>>,
    next_metric_id: i64,
    audits: HashMap<ExperimentId, Vec<AuditSummary>>,
    artifacts: Vec<StoredRunArtifact>,
    next_artifact_id: i64,
    bookmarks: Vec<StoredReproBookmark>,
    next_bookmark_id: i64,
    run_lineages: BTreeMap<ExperimentId, RunLineage>,
    experiment_guards: HashMap<ExperimentId, EarlyStopGuard>,
    gpu_policies: HashMap<ExperimentId, GpuPolicy>,
}

pub(crate) struct InMemoryStore {
    state: Mutex<StoreState>,
    record_metrics_calls: AtomicU64,
    list_log_chunks_calls: AtomicU64,
}

impl InMemoryStore {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(StoreState {
                next_event_id: 1,
                next_chunk_id: 1,
                next_metric_id: 1,
                next_artifact_id: 1,
                next_bookmark_id: 1,
                ..StoreState::default()
            }),
            record_metrics_calls: AtomicU64::new(0),
            list_log_chunks_calls: AtomicU64::new(0),
        }
    }

    pub(crate) fn record_metrics_call_count(&self) -> u64 {
        self.record_metrics_calls.load(Ordering::Relaxed)
    }

    pub(crate) fn list_log_chunks_call_count(&self) -> u64 {
        self.list_log_chunks_calls.load(Ordering::Relaxed)
    }

    pub(crate) fn reset_list_log_chunks_call_count(&self) {
        self.list_log_chunks_calls.store(0, Ordering::Relaxed);
    }
}

impl ExperimentStore for InMemoryStore {
    fn ensure_workspace(&self, record: &WorkspaceRecord) -> Result<(), CoreError> {
        let mut guard = lock_guard(&self.state);
        guard
            .workspaces
            .insert(record.workspace_id.clone(), record.clone());
        Ok(())
    }

    fn create_experiment(&self, exp: &NewExperiment) -> Result<ExperimentRecord, CoreError> {
        let mut guard = lock_guard(&self.state);
        if !guard.workspaces.contains_key(&exp.workspace_id) {
            return Err(CoreError::StorageFailure(format!(
                "workspace does not exist: {}",
                exp.workspace_id
            )));
        }
        if guard.experiments.contains_key(&exp.exp_id) {
            return Err(CoreError::StorageFailure(format!(
                "duplicate exp_id: {}",
                exp.exp_id
            )));
        }
        if let Some(ref key) = exp.idempotency_key {
            let index_key = (exp.workspace_id.clone(), key.clone());
            if guard.idempotency_index.contains_key(&index_key) {
                return Err(CoreError::StorageFailure(format!(
                    "duplicate idempotency_key: {key}"
                )));
            }
            guard
                .idempotency_index
                .insert(index_key, exp.exp_id.clone());
        }
        let record = ExperimentRecord {
            exp_id: exp.exp_id.clone(),
            workspace_id: exp.workspace_id.clone(),
            name: exp.name.clone(),
            idempotency_key: exp.idempotency_key.clone(),
            command: exp.command.clone(),
            cwd_rel: exp.cwd_rel.clone(),
            env: exp.env.clone(),
            target: exp.target.clone(),
            timeout_secs: exp.timeout_secs,
            status: ExperimentStatus::Queued,
            exit_code: None,
            os_pid: None,
            attempt_number: exp.attempt_number,
            parent_exp_id: exp.parent_exp_id.clone(),
            recovery_count: 0,
            created_at_ms: exp.created_at_ms,
            started_at_ms: None,
            finished_at_ms: None,
            updated_at_ms: exp.created_at_ms,
        };
        guard.experiments.insert(exp.exp_id.clone(), record.clone());
        let event_id = guard.next_event_id;
        guard.next_event_id += 1;
        guard
            .events
            .entry(exp.exp_id.clone())
            .or_default()
            .push(ExperimentEventRecord {
                event_id,
                exp_id: exp.exp_id.clone(),
                seq: 1,
                from_status: None,
                to_status: ExperimentStatus::Queued,
                reason: "created".to_owned(),
                created_at_ms: exp.created_at_ms,
            });
        Ok(record)
    }

    fn find_by_idempotency_key(
        &self,
        workspace_id: &WorkspaceId,
        key: &str,
    ) -> Result<Option<ExperimentRecord>, CoreError> {
        let guard = lock_guard(&self.state);
        let Some(exp_id) = guard
            .idempotency_index
            .get(&(workspace_id.clone(), key.to_owned()))
        else {
            return Ok(None);
        };
        Ok(guard.experiments.get(exp_id).cloned())
    }

    fn get_experiment(&self, exp_id: &ExperimentId) -> Result<Option<ExperimentRecord>, CoreError> {
        let guard = lock_guard(&self.state);
        Ok(guard.experiments.get(exp_id).cloned())
    }

    fn list_experiments(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<ExperimentBrief>, CoreError> {
        let guard = lock_guard(&self.state);
        let mut items: Vec<ExperimentBrief> = guard
            .experiments
            .values()
            .filter(|rec| &rec.workspace_id == workspace_id)
            .map(|rec| ExperimentBrief {
                exp_id: rec.exp_id.clone(),
                name: rec.name.clone(),
                status: rec.status,
                exit_code: rec.exit_code,
                updated_at_ms: rec.updated_at_ms,
            })
            .collect();
        items.sort_by(|a, b| {
            b.updated_at_ms
                .cmp(&a.updated_at_ms)
                .then_with(|| b.exp_id.cmp(&a.exp_id))
        });
        items.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        Ok(items)
    }

    fn transition_status(
        &self,
        transition: &StatusTransition,
    ) -> Result<ExperimentRecord, CoreError> {
        let mut guard = lock_guard(&self.state);
        let current_status = guard
            .experiments
            .get(&transition.exp_id)
            .map(|rec| rec.status)
            .ok_or_else(|| {
                CoreError::NotFound(format!("experiment not found: {}", transition.exp_id))
            })?;
        if current_status != transition.expected_from {
            return Err(CoreError::InvalidStateTransition {
                from: current_status.to_string(),
                to: transition.to_status.to_string(),
                reason: format!(
                    "expected current status {}, found {}",
                    transition.expected_from, current_status
                ),
            });
        }
        if !current_status.can_transition_to(transition.to_status) {
            return Err(CoreError::InvalidStateTransition {
                from: current_status.to_string(),
                to: transition.to_status.to_string(),
                reason: "illegal state transition".to_owned(),
            });
        }

        let updated = {
            let Some(rec) = guard.experiments.get_mut(&transition.exp_id) else {
                return Err(CoreError::NotFound(format!(
                    "experiment not found: {}",
                    transition.exp_id
                )));
            };
            rec.status = transition.to_status;
            if transition.exit_code.is_some() {
                rec.exit_code = transition.exit_code;
            }
            if transition.os_pid.is_some() {
                rec.os_pid = transition.os_pid;
            }
            if transition.to_status == ExperimentStatus::Running && rec.started_at_ms.is_none() {
                rec.started_at_ms = Some(transition.now_ms);
            }
            if transition.to_status.is_terminal() {
                rec.finished_at_ms = Some(transition.now_ms);
            }
            if transition.to_status == ExperimentStatus::Orphaned {
                rec.recovery_count = rec.recovery_count.saturating_add(1);
            }
            rec.updated_at_ms = transition.now_ms;
            rec.clone()
        };

        let event_id = guard.next_event_id;
        guard.next_event_id += 1;
        let events = guard.events.entry(transition.exp_id.clone()).or_default();
        let next_seq = u64::try_from(events.len()).unwrap_or(0).saturating_add(1);
        events.push(ExperimentEventRecord {
            event_id,
            exp_id: transition.exp_id.clone(),
            seq: next_seq,
            from_status: Some(current_status),
            to_status: transition.to_status,
            reason: transition.reason.clone(),
            created_at_ms: transition.now_ms,
        });
        Ok(updated)
    }

    fn set_experiment_pid(
        &self,
        exp_id: &ExperimentId,
        os_pid: u32,
        now_ms: i64,
    ) -> Result<(), CoreError> {
        let mut guard = lock_guard(&self.state);
        let rec = guard
            .experiments
            .get_mut(exp_id)
            .ok_or_else(|| CoreError::NotFound(format!("experiment not found: {exp_id}")))?;
        rec.os_pid = Some(os_pid);
        rec.updated_at_ms = now_ms;
        Ok(())
    }

    fn list_experiment_events(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Vec<ExperimentEventRecord>, CoreError> {
        let guard = lock_guard(&self.state);
        Ok(guard.events.get(exp_id).cloned().unwrap_or_default())
    }

    fn append_log_chunk(&self, chunk: &NewLogChunk) -> Result<LogChunkRecord, CoreError> {
        let mut guard = lock_guard(&self.state);
        let chunk_id = guard.next_chunk_id;
        guard.next_chunk_id += 1;
        let record = LogChunkRecord {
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
        };
        guard
            .chunks
            .entry(chunk.exp_id.clone())
            .or_default()
            .push(record.clone());
        Ok(record)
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
        let guard = lock_guard(&self.state);
        let terms = parse_structured_search_terms(query);
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let max_items = usize::try_from(limit).unwrap_or(usize::MAX);
        let chunks = guard.chunks.get(exp_id).cloned().unwrap_or_default();
        let has_non_ascii_terms = terms.iter().any(|term| !term.text.is_ascii());
        let mut matches: Vec<LogChunkRecord> = chunks
            .into_iter()
            .filter(|chunk| stream.is_none_or(|s| chunk.stream == s))
            .filter(|chunk| after_seq.is_none_or(|seq| chunk.seq > seq))
            .filter(|chunk| {
                let lower = if has_non_ascii_terms {
                    chunk.content_text.to_lowercase()
                } else {
                    chunk.content_text.to_ascii_lowercase()
                };
                terms
                    .iter()
                    .all(|term| chunk_matches_structured_term(&lower, term))
            })
            .collect();
        matches.sort_by_key(|chunk| (chunk.seq, chunk.chunk_id));
        matches.truncate(max_items);
        Ok(matches)
    }

    fn list_log_chunks(
        &self,
        exp_id: &ExperimentId,
        stream: Option<LogStream>,
        after_seq: Option<u64>,
        limit: u32,
        tail: bool,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        self.list_log_chunks_calls.fetch_add(1, Ordering::Relaxed);
        if limit == 0 {
            return Ok(Vec::new());
        }
        let guard = lock_guard(&self.state);
        let max_items = usize::try_from(limit).unwrap_or(usize::MAX);
        let mut items: Vec<LogChunkRecord> = guard
            .chunks
            .get(exp_id)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|chunk| stream.is_none_or(|s| chunk.stream == s))
            .filter(|chunk| after_seq.is_none_or(|seq| chunk.seq > seq))
            .collect();
        items.sort_by_key(|chunk| (chunk.seq, chunk.chunk_id));
        if tail && items.len() > max_items {
            let start = items.len().saturating_sub(max_items);
            items = items.split_off(start);
        } else {
            items.truncate(max_items);
        }
        Ok(items)
    }

    fn log_compression_stats(&self, exp_id: &ExperimentId) -> Result<CompressionStats, CoreError> {
        let guard = lock_guard(&self.state);
        let chunks = guard.chunks.get(exp_id);
        let mut raw_bytes = 0u64;
        let mut compacted_bytes = 0u64;
        let mut has_fatal_trace = false;
        if let Some(list) = chunks {
            for chunk in list {
                raw_bytes = raw_bytes.saturating_add(u64::try_from(chunk.raw_bytes).unwrap_or(0));
                compacted_bytes = compacted_bytes
                    .saturating_add(u64::try_from(chunk.compacted_bytes).unwrap_or(0));
                if chunk.has_fatal_trace {
                    has_fatal_trace = true;
                }
            }
        }
        Ok(CompressionStats::from_totals(
            raw_bytes,
            compacted_bytes,
            has_fatal_trace,
        ))
    }

    fn record_metrics(
        &self,
        exp_id: &ExperimentId,
        source_seq: u64,
        recorded_at_ms: i64,
        metrics: &[ExtractedMetric],
    ) -> Result<(), CoreError> {
        self.record_metrics_calls.fetch_add(1, Ordering::Relaxed);
        let mut guard = lock_guard(&self.state);
        let mut next_id = guard.next_metric_id;
        let entry = guard.metrics.entry(exp_id.clone()).or_default();
        for item in metrics {
            entry.push(MetricRecord {
                metric_id: next_id,
                exp_id: exp_id.clone(),
                name: item.name.clone(),
                step: item.step,
                epoch: item.epoch,
                value_f64: item.value_f64,
                special_value: item.special_value,
                unit: item.unit.clone(),
                is_anomaly: item.is_anomaly,
                source_seq,
                recorded_at_ms,
            });
            next_id += 1;
        }
        guard.next_metric_id = next_id;
        Ok(())
    }

    fn query_metrics(&self, query: &MetricQuery) -> Result<Vec<MetricRecord>, CoreError> {
        if query.limit == 0 {
            return Ok(Vec::new());
        }
        let allowed_names: Option<Vec<&str>> = match query.names.as_deref() {
            Some(names) => {
                let trimmed: Vec<&str> = names
                    .iter()
                    .map(|name| name.trim())
                    .filter(|name| !name.is_empty())
                    .collect();
                if trimmed.is_empty() {
                    return Ok(Vec::new());
                }
                Some(trimmed)
            }
            None => None,
        };
        let guard = lock_guard(&self.state);
        let max_items = usize::try_from(query.limit).unwrap_or(usize::MAX);
        let items: Vec<MetricRecord> = guard
            .metrics
            .get(&query.exp_id)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|metric| {
                allowed_names.as_ref().is_none_or(|allowed| {
                    allowed.iter().any(|name| {
                        *name == metric.name || name.to_ascii_lowercase() == metric.name
                    })
                })
            })
            .collect();
        if items.len() > max_items {
            return Ok(retain_saturated_metrics(
                items,
                max_items,
                query.limit > MAX_LOG_LIMIT,
            ));
        }
        Ok(items)
    }

    fn record_audit(
        &self,
        exp_id: &ExperimentId,
        summary: &AuditSummary,
        _created_at_ms: i64,
    ) -> Result<(), CoreError> {
        let mut guard = lock_guard(&self.state);
        guard
            .audits
            .entry(exp_id.clone())
            .or_default()
            .push(summary.clone());
        Ok(())
    }

    fn get_latest_audit(&self, exp_id: &ExperimentId) -> Result<Option<AuditSummary>, CoreError> {
        let guard = lock_guard(&self.state);
        Ok(guard
            .audits
            .get(exp_id)
            .and_then(|list| list.last().cloned()))
    }

    fn mark_stale_running_as_orphaned(
        &self,
        workspace_id: &WorkspaceId,
        exp_id: Option<&ExperimentId>,
        reason: &str,
        now_ms: i64,
    ) -> Result<Vec<ExperimentId>, CoreError> {
        let mut guard = lock_guard(&self.state);
        let target_ids: Vec<ExperimentId> = guard
            .experiments
            .values()
            .filter(|rec| &rec.workspace_id == workspace_id)
            .filter(|rec| exp_id.is_none_or(|id| &rec.exp_id == id))
            .filter(|rec| rec.status == ExperimentStatus::Running)
            .map(|rec| rec.exp_id.clone())
            .collect();

        for id in &target_ids {
            if let Some(rec) = guard.experiments.get_mut(id) {
                rec.status = ExperimentStatus::Orphaned;
                rec.recovery_count = rec.recovery_count.saturating_add(1);
                rec.finished_at_ms = Some(now_ms);
                rec.updated_at_ms = now_ms;
            }
            let event_id = guard.next_event_id;
            guard.next_event_id += 1;
            let events = guard.events.entry(id.clone()).or_default();
            let seq = u64::try_from(events.len()).unwrap_or(0).saturating_add(1);
            events.push(ExperimentEventRecord {
                event_id,
                exp_id: id.clone(),
                seq,
                from_status: Some(ExperimentStatus::Running),
                to_status: ExperimentStatus::Orphaned,
                reason: reason.to_owned(),
                created_at_ms: now_ms,
            });
        }
        Ok(target_ids)
    }

    fn workspace_counts(&self, workspace_id: &WorkspaceId) -> Result<StatusCounts, CoreError> {
        let guard = lock_guard(&self.state);
        let mut counts = StatusCounts::default();
        for rec in guard
            .experiments
            .values()
            .filter(|rec| &rec.workspace_id == workspace_id)
        {
            match rec.status {
                ExperimentStatus::Queued => counts.queued += 1,
                ExperimentStatus::Running => counts.running += 1,
                ExperimentStatus::Succeeded => counts.succeeded += 1,
                ExperimentStatus::Failed => counts.failed += 1,
                ExperimentStatus::Cancelled => counts.cancelled += 1,
                ExperimentStatus::Orphaned => counts.orphaned += 1,
                ExperimentStatus::TimedOut => counts.timed_out += 1,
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
            if !candidate.is_text {
                candidate.text_excerpt = None;
            }
            let _ = i64::try_from(candidate.size_bytes).map_err(|_| {
                CoreError::InvalidInput(format!(
                    "run_artifacts.size_bytes exceeds i64 range: {}",
                    candidate.size_bytes
                ))
            })?;
            normalized.push(candidate);
        }
        if normalized.is_empty() {
            return Ok(());
        }
        let mut guard = lock_guard(&self.state);
        if !guard.experiments.contains_key(exp_id) {
            return Err(CoreError::StorageFailure(format!(
                "experiment does not exist: {exp_id}"
            )));
        }
        for entry in normalized {
            let existing_idx = guard.artifacts.iter().position(|stored| {
                &stored.exp_id == exp_id
                    && stored.entry.path_rel == entry.path_rel
                    && stored.entry.change_kind == entry.change_kind
            });
            if let Some(idx) = existing_idx {
                guard.artifacts[idx].entry = entry;
                guard.artifacts[idx].recorded_at_ms = now_ms;
            } else {
                let artifact_id = guard.next_artifact_id;
                guard.next_artifact_id += 1;
                guard.artifacts.push(StoredRunArtifact {
                    artifact_id,
                    exp_id: exp_id.clone(),
                    entry,
                    recorded_at_ms: now_ms,
                });
            }
        }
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
        let max_items = usize::try_from(limit.min(MAX_PHASE_A_ITEM_LIMIT)).unwrap_or(usize::MAX);
        let guard = lock_guard(&self.state);
        let mut items: Vec<&StoredRunArtifact> = guard
            .artifacts
            .iter()
            .filter(|stored| &stored.exp_id == exp_id)
            .collect();
        items.sort_by(|left, right| {
            right
                .recorded_at_ms
                .cmp(&left.recorded_at_ms)
                .then_with(|| left.entry.path_rel.cmp(&right.entry.path_rel))
                .then_with(|| right.artifact_id.cmp(&left.artifact_id))
        });
        items.truncate(max_items);
        Ok(items
            .into_iter()
            .map(|stored| stored.entry.clone())
            .collect())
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
        let terms = parse_structured_search_terms(query);
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let max_items = usize::try_from(limit.min(MAX_PHASE_A_ITEM_LIMIT)).unwrap_or(usize::MAX);
        let guard = lock_guard(&self.state);
        let workspace_exp_ids: HashSet<ExperimentId> = guard
            .experiments
            .values()
            .filter(|rec| &rec.workspace_id == workspace_id)
            .map(|rec| rec.exp_id.clone())
            .collect();
        let mut items: Vec<&StoredRunArtifact> = guard
            .artifacts
            .iter()
            .filter(|stored| workspace_exp_ids.contains(&stored.exp_id))
            .filter(|stored| {
                let excerpt_lower = stored
                    .entry
                    .text_excerpt
                    .as_deref()
                    .unwrap_or("")
                    .to_lowercase();
                let path_lower = stored.entry.path_rel.to_lowercase();
                terms.iter().all(|term| {
                    excerpt_lower.contains(term.text.as_str())
                        || path_lower.contains(term.text.as_str())
                })
            })
            .collect();
        items.sort_by(|left, right| {
            right
                .recorded_at_ms
                .cmp(&left.recorded_at_ms)
                .then_with(|| left.entry.path_rel.cmp(&right.entry.path_rel))
                .then_with(|| right.artifact_id.cmp(&left.artifact_id))
        });
        items.truncate(max_items);
        Ok(items
            .into_iter()
            .map(|stored| stored.entry.clone())
            .collect())
    }

    fn upsert_repro_bookmark(&self, bookmark: &ReproBookmark) -> Result<i64, CoreError> {
        bookmark.validate()?;
        let mut guard = lock_guard(&self.state);
        if let Some(exp_id) = bookmark.exp_id.as_ref() {
            let belongs_to_workspace = guard
                .experiments
                .get(exp_id)
                .is_some_and(|record| record.workspace_id == bookmark.workspace_id);
            if !belongs_to_workspace {
                return Err(CoreError::InvalidInput(format!(
                    "bookmark exp_id must reference an experiment in workspace {}: {exp_id}",
                    bookmark.workspace_id
                )));
            }
        }
        let existing_idx = guard.bookmarks.iter().position(|stored| {
            stored.bookmark.workspace_id == bookmark.workspace_id
                && stored.bookmark.kind == bookmark.kind
                && stored.bookmark.bookmark_key == bookmark.bookmark_key
        });
        if let Some(idx) = existing_idx {
            let bookmark_id = guard.bookmarks[idx].bookmark_id;
            let created_at_ms = guard.bookmarks[idx].bookmark.created_at_ms;
            let mut updated = bookmark.clone();
            updated.created_at_ms = created_at_ms;
            guard.bookmarks[idx].bookmark = updated;
            return Ok(bookmark_id);
        }
        let bookmark_id = guard.next_bookmark_id;
        guard.next_bookmark_id += 1;
        guard.bookmarks.push(StoredReproBookmark {
            bookmark_id,
            bookmark: bookmark.clone(),
        });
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
        let max_items = usize::try_from(limit.min(MAX_PHASE_A_ITEM_LIMIT)).unwrap_or(usize::MAX);
        let guard = lock_guard(&self.state);
        let mut items: Vec<&StoredReproBookmark> = guard
            .bookmarks
            .iter()
            .filter(|stored| &stored.bookmark.workspace_id == workspace_id)
            .collect();
        items.sort_by(|left, right| {
            right
                .bookmark
                .updated_at_ms
                .cmp(&left.bookmark.updated_at_ms)
                .then_with(|| right.bookmark_id.cmp(&left.bookmark_id))
        });
        items.truncate(max_items);
        Ok(items
            .into_iter()
            .map(|stored| stored.bookmark.clone())
            .collect())
    }

    fn record_run_lineage(&self, lineage: &RunLineage) -> Result<(), CoreError> {
        lineage.validate()?;
        let mut guard = lock_guard(&self.state);
        if !guard.experiments.contains_key(&lineage.exp_id) {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {}",
                lineage.exp_id
            )));
        }
        guard
            .run_lineages
            .insert(lineage.exp_id.clone(), lineage.clone());
        Ok(())
    }

    fn get_run_lineage(&self, exp_id: &ExperimentId) -> Result<Option<RunLineage>, CoreError> {
        let guard = lock_guard(&self.state);
        Ok(guard.run_lineages.get(exp_id).cloned())
    }

    fn list_queued_experiments(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<ExperimentRecord>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let guard = lock_guard(&self.state);
        let mut items: Vec<ExperimentRecord> = guard
            .experiments
            .values()
            .filter(|rec| {
                &rec.workspace_id == workspace_id && rec.status == ExperimentStatus::Queued
            })
            .cloned()
            .collect();
        items.sort_by(|left, right| {
            left.created_at_ms
                .cmp(&right.created_at_ms)
                .then_with(|| left.exp_id.cmp(&right.exp_id))
        });
        items.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        Ok(items)
    }

    fn set_experiment_guard(
        &self,
        exp_id: &ExperimentId,
        guard: Option<&EarlyStopGuard>,
    ) -> Result<(), CoreError> {
        if let Some(g) = guard {
            g.validate()?;
        }
        let mut state = lock_guard(&self.state);
        if !state.experiments.contains_key(exp_id) {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        }
        match guard {
            Some(g) => {
                state.experiment_guards.insert(exp_id.clone(), g.clone());
            }
            None => {
                state.experiment_guards.remove(exp_id);
            }
        }
        Ok(())
    }

    fn get_experiment_guard(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Option<EarlyStopGuard>, CoreError> {
        let state = lock_guard(&self.state);
        if !state.experiments.contains_key(exp_id) {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        }
        Ok(state.experiment_guards.get(exp_id).cloned())
    }

    fn set_experiment_gpu_policy(
        &self,
        exp_id: &ExperimentId,
        policy: Option<&GpuPolicy>,
    ) -> Result<(), CoreError> {
        if let Some(p) = policy {
            p.validate()?;
        }
        let mut guard = lock_guard(&self.state);
        if !guard.experiments.contains_key(exp_id) {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        }
        match policy {
            Some(p) => {
                guard.gpu_policies.insert(exp_id.clone(), *p);
            }
            None => {
                guard.gpu_policies.remove(exp_id);
            }
        }
        Ok(())
    }

    fn get_experiment_gpu_policy(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Option<GpuPolicy>, CoreError> {
        let guard = lock_guard(&self.state);
        if !guard.experiments.contains_key(exp_id) {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        }
        Ok(guard.gpu_policies.get(exp_id).copied())
    }
}

#[derive(Clone)]
pub(crate) struct FakeRouteOutcome {
    pub(crate) chunks: Vec<(LogStream, Vec<u8>)>,
    pub(crate) exit_code: Option<i32>,
    pub(crate) os_pid: Option<u32>,
}

#[derive(Clone)]
pub(crate) enum FakeExecBehavior {
    Complete {
        chunks: Vec<(LogStream, Vec<u8>)>,
        exit_code: Option<i32>,
        os_pid: Option<u32>,
    },
    CompleteWithClockSteps {
        steps: Vec<(LogStream, Vec<u8>, i64)>,
        clock: Arc<FakeClock>,
        exit_code: Option<i32>,
        os_pid: Option<u32>,
    },
    WaitForCancel {
        started: Arc<Notify>,
        os_pid: u32,
    },
    BurstThenWaitForCancel {
        burst_chunks: Vec<(LogStream, Vec<u8>)>,
        burst_sent: Arc<Notify>,
        post_cancel_chunks: Vec<(LogStream, Vec<u8>)>,
        os_pid: u32,
    },
    EmitThenWaitForRelease {
        chunks: Vec<(LogStream, Vec<u8>)>,
        emitted: Arc<Notify>,
        release: Arc<Notify>,
        exit_code: Option<i32>,
        os_pid: u32,
    },
    RoutedByEnv {
        env_key: String,
        routes: HashMap<String, FakeRouteOutcome>,
    },
    Sequential {
        outcomes: Vec<FakeRouteOutcome>,
    },
    TimedOut {
        os_pid: Option<u32>,
    },
    SilentTimedOut {
        os_pid: Option<u32>,
    },
    FailWithExecutionError {
        message: String,
    },
    WaitForCancelThenError {
        started: Arc<Notify>,
        error_message: String,
        os_pid: u32,
    },
}

pub(crate) struct FakeExecutor {
    target_kind: ExecTargetKind,
    behavior: FakeExecBehavior,
    invocations: AtomicU64,
}

impl FakeExecutor {
    pub(crate) fn completing(
        chunks: Vec<(LogStream, Vec<u8>)>,
        exit_code: Option<i32>,
        os_pid: Option<u32>,
    ) -> Self {
        Self {
            target_kind: ExecTargetKind::Local,
            behavior: FakeExecBehavior::Complete {
                chunks,
                exit_code,
                os_pid,
            },
            invocations: AtomicU64::new(0),
        }
    }

    pub(crate) fn completing_with_clock_steps(
        steps: Vec<(LogStream, Vec<u8>, i64)>,
        clock: Arc<FakeClock>,
        exit_code: Option<i32>,
        os_pid: Option<u32>,
    ) -> Self {
        Self {
            target_kind: ExecTargetKind::Local,
            behavior: FakeExecBehavior::CompleteWithClockSteps {
                steps,
                clock,
                exit_code,
                os_pid,
            },
            invocations: AtomicU64::new(0),
        }
    }

    pub(crate) fn wait_for_cancel(started: Arc<Notify>, os_pid: u32) -> Self {
        Self {
            target_kind: ExecTargetKind::Local,
            behavior: FakeExecBehavior::WaitForCancel { started, os_pid },
            invocations: AtomicU64::new(0),
        }
    }

    pub(crate) fn burst_then_wait_for_cancel(
        burst_chunks: Vec<(LogStream, Vec<u8>)>,
        burst_sent: Arc<Notify>,
        post_cancel_chunks: Vec<(LogStream, Vec<u8>)>,
        os_pid: u32,
    ) -> Self {
        Self {
            target_kind: ExecTargetKind::Local,
            behavior: FakeExecBehavior::BurstThenWaitForCancel {
                burst_chunks,
                burst_sent,
                post_cancel_chunks,
                os_pid,
            },
            invocations: AtomicU64::new(0),
        }
    }

    pub(crate) fn emit_then_wait_for_release(
        chunks: Vec<(LogStream, Vec<u8>)>,
        emitted: Arc<Notify>,
        release: Arc<Notify>,
        exit_code: Option<i32>,
        os_pid: u32,
    ) -> Self {
        Self {
            target_kind: ExecTargetKind::Local,
            behavior: FakeExecBehavior::EmitThenWaitForRelease {
                chunks,
                emitted,
                release,
                exit_code,
                os_pid,
            },
            invocations: AtomicU64::new(0),
        }
    }

    pub(crate) fn routed_by_env(
        env_key: impl Into<String>,
        routes: HashMap<String, FakeRouteOutcome>,
    ) -> Self {
        Self {
            target_kind: ExecTargetKind::Local,
            behavior: FakeExecBehavior::RoutedByEnv {
                env_key: env_key.into(),
                routes,
            },
            invocations: AtomicU64::new(0),
        }
    }

    pub(crate) fn sequential(outcomes: Vec<FakeRouteOutcome>) -> Self {
        Self {
            target_kind: ExecTargetKind::Local,
            behavior: FakeExecBehavior::Sequential { outcomes },
            invocations: AtomicU64::new(0),
        }
    }

    pub(crate) fn timed_out(os_pid: Option<u32>) -> Self {
        Self {
            target_kind: ExecTargetKind::Local,
            behavior: FakeExecBehavior::TimedOut { os_pid },
            invocations: AtomicU64::new(0),
        }
    }

    pub(crate) fn silent_timed_out(os_pid: Option<u32>) -> Self {
        Self {
            target_kind: ExecTargetKind::Local,
            behavior: FakeExecBehavior::SilentTimedOut { os_pid },
            invocations: AtomicU64::new(0),
        }
    }

    pub(crate) fn failing_with_error(message: impl Into<String>) -> Self {
        Self {
            target_kind: ExecTargetKind::Local,
            behavior: FakeExecBehavior::FailWithExecutionError {
                message: message.into(),
            },
            invocations: AtomicU64::new(0),
        }
    }

    pub(crate) fn wait_for_cancel_then_error(
        started: Arc<Notify>,
        error_message: impl Into<String>,
        os_pid: u32,
    ) -> Self {
        Self {
            target_kind: ExecTargetKind::Local,
            behavior: FakeExecBehavior::WaitForCancelThenError {
                started,
                error_message: error_message.into(),
                os_pid,
            },
            invocations: AtomicU64::new(0),
        }
    }

    pub(crate) fn invocation_count(&self) -> u64 {
        self.invocations.load(Ordering::Relaxed)
    }
}

impl CommandExecutor for FakeExecutor {
    fn target_kind(&self) -> ExecTargetKind {
        self.target_kind
    }

    fn execute<'a>(
        &'a self,
        request: &'a ExecRequest,
        cancel: CancelToken,
        sink: Arc<dyn LogStreamSink>,
    ) -> Pin<Box<dyn Future<Output = Result<ExecOutcome, CoreError>> + Send + 'a>> {
        let call_idx = self.invocations.fetch_add(1, Ordering::Relaxed);
        let behavior = self.behavior.clone();
        let request_env = request.env.clone();
        Box::pin(async move {
            match behavior {
                FakeExecBehavior::Complete {
                    chunks,
                    exit_code,
                    os_pid,
                } => {
                    if let Some(pid) = os_pid {
                        sink.on_pid(pid);
                    }
                    for (stream, bytes) in chunks {
                        sink.on_chunk(stream, &bytes);
                    }
                    Ok(ExecOutcome {
                        exit_code,
                        os_pid,
                        termination: ExecTermination::Completed,
                        duration_ms: 10,
                    })
                }
                FakeExecBehavior::CompleteWithClockSteps {
                    steps,
                    clock,
                    exit_code,
                    os_pid,
                } => {
                    if let Some(pid) = os_pid {
                        sink.on_pid(pid);
                    }
                    for (stream, bytes, advance_ms) in steps {
                        if advance_ms > 0 {
                            clock.advance(advance_ms);
                        }
                        sink.on_chunk(stream, &bytes);
                    }
                    Ok(ExecOutcome {
                        exit_code,
                        os_pid,
                        termination: ExecTermination::Completed,
                        duration_ms: 10,
                    })
                }
                FakeExecBehavior::WaitForCancel { started, os_pid } => {
                    sink.on_pid(os_pid);
                    sink.on_chunk(LogStream::Stdout, b"started long running experiment\n");
                    started.notify_waiters();
                    cancel.cancelled().await;
                    Ok(ExecOutcome {
                        exit_code: None,
                        os_pid: Some(os_pid),
                        termination: ExecTermination::Cancelled,
                        duration_ms: 25,
                    })
                }
                FakeExecBehavior::BurstThenWaitForCancel {
                    burst_chunks,
                    burst_sent,
                    post_cancel_chunks,
                    os_pid,
                } => {
                    sink.on_pid(os_pid);
                    for (stream, bytes) in burst_chunks {
                        sink.on_chunk(stream, &bytes);
                    }
                    burst_sent.notify_waiters();
                    cancel.cancelled().await;
                    for (stream, bytes) in post_cancel_chunks {
                        sink.on_chunk(stream, &bytes);
                    }
                    Ok(ExecOutcome {
                        exit_code: None,
                        os_pid: Some(os_pid),
                        termination: ExecTermination::Cancelled,
                        duration_ms: 25,
                    })
                }
                FakeExecBehavior::EmitThenWaitForRelease {
                    chunks,
                    emitted,
                    release,
                    exit_code,
                    os_pid,
                } => {
                    sink.on_pid(os_pid);
                    for (stream, bytes) in chunks {
                        sink.on_chunk(stream, &bytes);
                    }
                    emitted.notify_waiters();
                    release.notified().await;
                    Ok(ExecOutcome {
                        exit_code,
                        os_pid: Some(os_pid),
                        termination: ExecTermination::Completed,
                        duration_ms: 50,
                    })
                }
                FakeExecBehavior::RoutedByEnv { env_key, routes } => {
                    let route_val = request_env.get(&env_key).ok_or_else(|| {
                        CoreError::InvalidInput(format!("missing route env key: {env_key}"))
                    })?;
                    let outcome = routes.get(route_val).ok_or_else(|| {
                        CoreError::InvalidInput(format!("unknown route env value: {route_val}"))
                    })?;
                    if let Some(pid) = outcome.os_pid {
                        sink.on_pid(pid);
                    }
                    for (stream, bytes) in &outcome.chunks {
                        sink.on_chunk(*stream, bytes);
                    }
                    Ok(ExecOutcome {
                        exit_code: outcome.exit_code,
                        os_pid: outcome.os_pid,
                        termination: ExecTermination::Completed,
                        duration_ms: 15,
                    })
                }
                FakeExecBehavior::Sequential { outcomes } => {
                    let idx = usize::try_from(call_idx)
                        .unwrap_or(usize::MAX)
                        .min(outcomes.len().saturating_sub(1));
                    let Some(outcome) = outcomes.get(idx) else {
                        return Err(CoreError::InternalError(
                            "sequential fake executor has no outcomes".to_owned(),
                        ));
                    };
                    if let Some(pid) = outcome.os_pid {
                        sink.on_pid(pid);
                    }
                    for (stream, bytes) in &outcome.chunks {
                        sink.on_chunk(*stream, bytes);
                    }
                    Ok(ExecOutcome {
                        exit_code: outcome.exit_code,
                        os_pid: outcome.os_pid,
                        termination: ExecTermination::Completed,
                        duration_ms: 12,
                    })
                }
                FakeExecBehavior::TimedOut { os_pid } => {
                    if let Some(pid) = os_pid {
                        sink.on_pid(pid);
                    }
                    sink.on_chunk(LogStream::Stderr, b"process exceeded timeout\n");
                    Ok(ExecOutcome {
                        exit_code: None,
                        os_pid,
                        termination: ExecTermination::TimedOut,
                        duration_ms: 1_000,
                    })
                }
                FakeExecBehavior::SilentTimedOut { os_pid } => {
                    if let Some(pid) = os_pid {
                        sink.on_pid(pid);
                    }
                    Ok(ExecOutcome {
                        exit_code: None,
                        os_pid,
                        termination: ExecTermination::TimedOut,
                        duration_ms: 1_000,
                    })
                }
                FakeExecBehavior::FailWithExecutionError { message } => {
                    Err(CoreError::ExecutionFailure(message))
                }
                FakeExecBehavior::WaitForCancelThenError {
                    started,
                    error_message,
                    os_pid,
                } => {
                    sink.on_pid(os_pid);
                    sink.on_chunk(LogStream::Stdout, b"running until cancelled\n");
                    started.notify_waiters();
                    cancel.cancelled().await;
                    Err(CoreError::ExecutionFailure(error_message))
                }
            }
        })
    }
}

pub(crate) struct FakeLogProcessor;

impl LogProcessor for FakeLogProcessor {
    fn process_chunk(&self, stream: LogStream, raw: &[u8]) -> ProcessedLogChunk {
        let text = String::from_utf8_lossy(raw);
        let raw_line_count = text.lines().count();
        let mut kept_lines = Vec::new();
        let mut metrics = Vec::new();
        let mut has_fatal_trace = false;
        let mut current_step = None;

        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("NOISE:") {
                continue;
            }
            if trimmed.contains("Traceback") || trimmed.contains("OutOfMemoryError") {
                has_fatal_trace = true;
            }
            for token in trimmed.split_whitespace() {
                if let Some((key, val)) = token.split_once('=') {
                    if key == "step" {
                        current_step = val.parse::<i64>().ok();
                    } else if key == "loss" || key == "acc" {
                        let parsed = match val {
                            "NaN" | "nan" => Some(f64::NAN),
                            "inf" | "+inf" | "Infinity" => Some(f64::INFINITY),
                            "-inf" | "-Infinity" => Some(f64::NEG_INFINITY),
                            other => other.parse::<f64>().ok(),
                        };
                        if let Some(v) = parsed {
                            metrics.push(ExtractedMetric::from_f64(
                                key,
                                current_step,
                                Some(1),
                                v,
                                None,
                                false,
                            ));
                        }
                    }
                }
            }
            kept_lines.push(line);
        }

        let compacted_text = kept_lines.join("\n");
        let compacted_bytes = compacted_text.len();
        let compacted_line_count = kept_lines.len();
        ProcessedLogChunk {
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

pub(crate) struct JsonCompactingLogProcessor;

impl JsonCompactingLogProcessor {
    fn line_signature(line: &str) -> String {
        let mut sig = String::with_capacity(line.len());
        let mut prev_digit = false;
        for ch in line.chars() {
            if ch.is_ascii_digit() {
                if !prev_digit {
                    sig.push('#');
                    prev_digit = true;
                }
            } else {
                prev_digit = false;
                sig.push(ch);
            }
        }
        sig
    }
}

impl LogProcessor for JsonCompactingLogProcessor {
    fn process_chunk(&self, stream: LogStream, raw: &[u8]) -> ProcessedLogChunk {
        let text = String::from_utf8_lossy(raw);
        let raw_lines: Vec<&str> = text.lines().collect();
        let raw_line_count = raw_lines.len();
        let mut metrics = Vec::new();
        let mut has_fatal_trace = false;

        for line in &raw_lines {
            let trimmed = line.trim();
            if trimmed.contains("Traceback") || trimmed.contains("OutOfMemoryError") {
                has_fatal_trace = true;
            }
            if trimmed.starts_with('{')
                && trimmed.ends_with('}')
                && let Ok(serde_json::Value::Object(map)) =
                    serde_json::from_str::<serde_json::Value>(trimmed)
            {
                let step = map.get("step").and_then(serde_json::Value::as_i64);
                let epoch = map.get("epoch").and_then(serde_json::Value::as_i64);
                for (key, val) in &map {
                    if key == "step" || key == "epoch" {
                        continue;
                    }
                    if let Some(num) = val.as_f64() {
                        metrics.push(ExtractedMetric::from_f64(
                            key.as_str(),
                            step,
                            epoch,
                            num,
                            None,
                            false,
                        ));
                    }
                }
                continue;
            }
            let mut current_step = None;
            for token in trimmed.split_whitespace() {
                if let Some((key, val)) = token.split_once('=') {
                    if key == "step" {
                        current_step = val.parse::<i64>().ok();
                    } else if matches!(key, "loss" | "acc" | "eval_f1")
                        && let Ok(num) = val.parse::<f64>()
                    {
                        metrics.push(ExtractedMetric::from_f64(
                            key,
                            current_step,
                            Some(1),
                            num,
                            None,
                            false,
                        ));
                    }
                }
            }
        }

        let mut out_lines: Vec<String> = Vec::new();
        let mut idx = 0;
        while idx < raw_lines.len() {
            let sig = Self::line_signature(raw_lines[idx]);
            let mut run_end = idx + 1;
            while run_end < raw_lines.len() && Self::line_signature(raw_lines[run_end]) == sig {
                run_end += 1;
            }
            let run_len = run_end - idx;
            if run_len >= 4 {
                out_lines.push(raw_lines[idx].to_owned());
                out_lines.push(format!("[repeated {}x]", run_len - 2));
                out_lines.push(raw_lines[run_end - 1].to_owned());
            } else {
                for line in &raw_lines[idx..run_end] {
                    out_lines.push((*line).to_owned());
                }
            }
            idx = run_end;
        }

        let compacted_text = out_lines.join("\n");
        let compacted_bytes = compacted_text.len();
        let compacted_line_count = out_lines.len();
        ProcessedLogChunk {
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

#[derive(Debug, Clone)]
pub(crate) struct TerminalTransitionSnapshot {
    pub(crate) to_status: ExperimentStatus,
    pub(crate) chunks: Vec<LogChunkRecord>,
    pub(crate) metrics: Vec<MetricRecord>,
    pub(crate) raw_artifact_bytes: Option<Vec<u8>>,
}

pub(crate) struct ObservingTerminalStore {
    inner: Arc<InMemoryStore>,
    workspace_root: PathBuf,
    snapshots: Mutex<Vec<TerminalTransitionSnapshot>>,
}

impl ObservingTerminalStore {
    pub(crate) fn new(inner: Arc<InMemoryStore>, workspace_root: PathBuf) -> Self {
        Self {
            inner,
            workspace_root,
            snapshots: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn snapshots(&self) -> Vec<TerminalTransitionSnapshot> {
        lock_guard(&self.snapshots).clone()
    }
}

impl ExperimentStore for ObservingTerminalStore {
    fn ensure_workspace(&self, record: &WorkspaceRecord) -> Result<(), CoreError> {
        self.inner.ensure_workspace(record)
    }

    fn create_experiment(&self, exp: &NewExperiment) -> Result<ExperimentRecord, CoreError> {
        self.inner.create_experiment(exp)
    }

    fn find_by_idempotency_key(
        &self,
        workspace_id: &WorkspaceId,
        key: &str,
    ) -> Result<Option<ExperimentRecord>, CoreError> {
        self.inner.find_by_idempotency_key(workspace_id, key)
    }

    fn get_experiment(&self, exp_id: &ExperimentId) -> Result<Option<ExperimentRecord>, CoreError> {
        self.inner.get_experiment(exp_id)
    }

    fn list_experiments(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<ExperimentBrief>, CoreError> {
        self.inner.list_experiments(workspace_id, limit)
    }

    fn transition_status(
        &self,
        transition: &StatusTransition,
    ) -> Result<ExperimentRecord, CoreError> {
        if transition.to_status.is_terminal() {
            let chunks =
                self.inner
                    .list_log_chunks(&transition.exp_id, None, None, 1_000, false)?;
            let metrics = self.inner.query_metrics(&MetricQuery {
                exp_id: transition.exp_id.clone(),
                names: None,
                limit: 1_000,
            })?;
            let artifact_path = self
                .workspace_root
                .join(".siftrun/artifacts")
                .join(format!("{}.raw.log", transition.exp_id.as_str()));
            let raw_artifact_bytes = std::fs::read(&artifact_path).ok();
            lock_guard(&self.snapshots).push(TerminalTransitionSnapshot {
                to_status: transition.to_status,
                chunks,
                metrics,
                raw_artifact_bytes,
            });
        }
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
    ) -> Result<Vec<ExperimentEventRecord>, CoreError> {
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

    fn workspace_counts(&self, workspace_id: &WorkspaceId) -> Result<StatusCounts, CoreError> {
        self.inner.workspace_counts(workspace_id)
    }

    fn record_run_lineage(&self, lineage: &RunLineage) -> Result<(), CoreError> {
        self.inner.record_run_lineage(lineage)
    }

    fn get_run_lineage(&self, exp_id: &ExperimentId) -> Result<Option<RunLineage>, CoreError> {
        self.inner.get_run_lineage(exp_id)
    }

    fn list_queued_experiments(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<ExperimentRecord>, CoreError> {
        self.inner.list_queued_experiments(workspace_id, limit)
    }

    fn set_experiment_guard(
        &self,
        exp_id: &ExperimentId,
        guard: Option<&EarlyStopGuard>,
    ) -> Result<(), CoreError> {
        self.inner.set_experiment_guard(exp_id, guard)
    }

    fn get_experiment_guard(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Option<EarlyStopGuard>, CoreError> {
        self.inner.get_experiment_guard(exp_id)
    }

    fn set_experiment_gpu_policy(
        &self,
        exp_id: &ExperimentId,
        policy: Option<&GpuPolicy>,
    ) -> Result<(), CoreError> {
        self.inner.set_experiment_gpu_policy(exp_id, policy)
    }

    fn get_experiment_gpu_policy(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Option<GpuPolicy>, CoreError> {
        self.inner.get_experiment_gpu_policy(exp_id)
    }
}

pub(crate) struct UncoordMetricLogProcessor;

impl UncoordMetricLogProcessor {
    fn parse_scalar_and_unit(raw: &str) -> Option<(f64, Option<String>)> {
        match raw {
            "NaN" | "nan" => return Some((f64::NAN, None)),
            "inf" | "+inf" | "Infinity" => return Some((f64::INFINITY, None)),
            "-inf" | "-Infinity" => return Some((f64::NEG_INFINITY, None)),
            _ => {}
        }
        if let Some(num) = raw.strip_suffix("ms") {
            return num.parse::<f64>().ok().map(|v| (v, Some("ms".to_owned())));
        }
        if let Some(num) = raw.strip_suffix('s') {
            return num.parse::<f64>().ok().map(|v| (v, Some("s".to_owned())));
        }
        raw.parse::<f64>().ok().map(|v| (v, None))
    }
}

impl LogProcessor for UncoordMetricLogProcessor {
    fn process_chunk(&self, stream: LogStream, raw: &[u8]) -> ProcessedLogChunk {
        let text = String::from_utf8_lossy(raw);
        let raw_lines: Vec<&str> = text.lines().collect();
        let raw_line_count = raw_lines.len();
        let mut metrics = Vec::new();
        let mut has_fatal_trace = false;

        for line in &raw_lines {
            let trimmed = line.trim();
            if trimmed.contains("Traceback")
                || trimmed.contains("RuntimeError")
                || trimmed.contains("OutOfMemoryError")
            {
                has_fatal_trace = true;
            }
            let mut line_step: Option<i64> = None;
            let mut line_epoch: Option<i64> = None;
            for token in trimmed.split_whitespace() {
                if let Some((key, val)) = token.split_once('=') {
                    if key == "step" {
                        line_step = val.parse::<i64>().ok();
                    } else if key == "epoch" {
                        line_epoch = val.parse::<i64>().ok();
                    }
                }
            }
            for token in trimmed.split_whitespace() {
                if let Some((key, val)) = token.split_once('=')
                    && matches!(
                        key,
                        "latency" | "cache_hit" | "loss" | "acc" | "val_acc" | "grad_norm"
                    )
                    && let Some((num, unit)) = Self::parse_scalar_and_unit(val)
                {
                    metrics.push(ExtractedMetric::from_f64(
                        key, line_step, line_epoch, num, unit, false,
                    ));
                }
            }
        }

        let compacted_text = raw_lines.join("\n");
        let compacted_bytes = compacted_text.len();
        ProcessedLogChunk {
            stream,
            compacted_text,
            raw_bytes: raw.len(),
            compacted_bytes,
            raw_line_count,
            compacted_line_count: raw_line_count,
            has_fatal_trace,
            extracted_metrics: metrics,
        }
    }
}

pub(crate) fn find_python_binary() -> Option<String> {
    let candidates = if cfg!(windows) {
        ["python", "python3"]
    } else {
        ["python3", "python"]
    };
    for candidate in candidates {
        let ok = std::process::Command::new(candidate)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if ok {
            return Some(candidate.to_owned());
        }
    }
    None
}

pub(crate) fn is_process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;

        let filter = format!("PID eq {pid}");
        let Ok(out) = std::process::Command::new("tasklist")
            .args(["/FI", &filter, "/NH", "/FO", "CSV"])
            .stdin(Stdio::null())
            .creation_flags(0x0800_0000)
            .output()
        else {
            return false;
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        stdout.contains(&format!("\"{pid}\""))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

async fn kill_and_reap_test_child(child: &mut tokio::process::Child, fallback_pid: Option<u32>) {
    let target_pid = child.id().or(fallback_pid).filter(|&pid| pid > 0);
    #[cfg(unix)]
    if let Some(pgid) = target_pid {
        let target = format!("-{pgid}");
        let _ = tokio::process::Command::new("kill")
            .args(["-TERM", "--", &target])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
        tokio::time::sleep(Duration::from_millis(150)).await;
        let _ = tokio::process::Command::new("kill")
            .args(["-KILL", "--", &target])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }
    #[cfg(windows)]
    if let Some(pid) = target_pid {
        let pid_arg = pid.to_string();
        let _ = tokio::process::Command::new("taskkill")
            .args(["/PID", &pid_arg, "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000)
            .status()
            .await;
    }
    #[cfg(not(any(unix, windows)))]
    let _ = target_pid;

    let _ = child.kill().await;
    let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
}

pub(crate) struct LiveSubprocessExecutor;

impl LiveSubprocessExecutor {
    pub(crate) fn new() -> Self {
        Self
    }
}

impl CommandExecutor for LiveSubprocessExecutor {
    fn target_kind(&self) -> ExecTargetKind {
        ExecTargetKind::Local
    }

    fn execute<'a>(
        &'a self,
        request: &'a ExecRequest,
        cancel: CancelToken,
        sink: Arc<dyn LogStreamSink>,
    ) -> Pin<Box<dyn Future<Output = Result<ExecOutcome, CoreError>> + Send + 'a>> {
        Box::pin(async move {
            let start = Instant::now();
            if request.command.is_empty() {
                return Err(CoreError::InvalidInput("empty command".to_owned()));
            }
            let cwd = if request.cwd_rel == "." {
                request.workspace_root.clone()
            } else {
                request.workspace_root.join(&request.cwd_rel)
            };
            let mut cmd = tokio::process::Command::new(&request.command[0]);
            cmd.args(&request.command[1..])
                .current_dir(&cwd)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .env("PYTHONUNBUFFERED", "1");
            #[cfg(unix)]
            cmd.process_group(0);
            for (k, v) in &request.env {
                cmd.env(k, v);
            }
            let mut child = cmd
                .spawn()
                .map_err(|err| CoreError::ExecutionFailure(format!("spawn failed: {err}")))?;
            let os_pid = child.id();
            if let Some(pid) = os_pid {
                sink.on_pid(pid);
            }
            let stdout_task = child.stdout.take().map(|mut reader| {
                let sink_clone = Arc::clone(&sink);
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    loop {
                        match reader.read(&mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => sink_clone.on_chunk(LogStream::Stdout, &buf[..n]),
                        }
                    }
                })
            });
            let stderr_task = child.stderr.take().map(|mut reader| {
                let sink_clone = Arc::clone(&sink);
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    loop {
                        match reader.read(&mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => sink_clone.on_chunk(LogStream::Stderr, &buf[..n]),
                        }
                    }
                })
            });

            enum WaitOutcome {
                Exited(std::io::Result<std::process::ExitStatus>),
                Cancelled,
                TimedOut,
            }

            let wait_outcome = {
                let mut wait_fut = pin!(child.wait());
                let mut cancel_fut = pin!(cancel.cancelled());
                let mut timeout_fut = pin!(tokio::time::sleep(Duration::from_secs(
                    request.timeout_secs
                )));
                std::future::poll_fn(|cx| {
                    if let Poll::Ready(res) = wait_fut.as_mut().poll(cx) {
                        return Poll::Ready(WaitOutcome::Exited(res));
                    }
                    if cancel_fut.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(WaitOutcome::Cancelled);
                    }
                    if timeout_fut.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(WaitOutcome::TimedOut);
                    }
                    Poll::Pending
                })
                .await
            };

            let (termination, exit_code, drain_limit) = match wait_outcome {
                WaitOutcome::Exited(Ok(status)) => (
                    ExecTermination::Completed,
                    status.code(),
                    Duration::from_secs(2),
                ),
                WaitOutcome::Exited(Err(err)) => {
                    kill_and_reap_test_child(&mut child, os_pid).await;
                    return Err(CoreError::ExecutionFailure(format!("wait failed: {err}")));
                }
                WaitOutcome::Cancelled => {
                    kill_and_reap_test_child(&mut child, os_pid).await;
                    (ExecTermination::Cancelled, None, Duration::from_millis(250))
                }
                WaitOutcome::TimedOut => {
                    kill_and_reap_test_child(&mut child, os_pid).await;
                    (ExecTermination::TimedOut, None, Duration::from_millis(250))
                }
            };

            for task in [stdout_task, stderr_task].into_iter().flatten() {
                let mut handle = task;
                if tokio::time::timeout(drain_limit, &mut handle)
                    .await
                    .is_err()
                {
                    handle.abort();
                    let _ = handle.await;
                }
            }

            Ok(ExecOutcome {
                exit_code,
                os_pid,
                termination,
                duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            })
        })
    }
}

#[cfg(test)]
mod gpu_policy_double_tests {
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::path::PathBuf;
    use std::sync::Arc;

    use siftrun_core::{
        CONFIG_SCHEMA_VERSION, ErrorCode, ExecTargetSpec, ExperimentId, ExperimentStore, GpuPolicy,
        NewExperiment, WorkspaceId, WorkspaceRecord,
    };

    use super::{InMemoryStore, ObservingTerminalStore};

    #[test]
    fn in_memory_and_observing_store_gpu_policy_semantics_match_sqlite()
    -> Result<(), Box<dyn Error>> {
        let base = Arc::new(InMemoryStore::new());
        let observing = ObservingTerminalStore::new(Arc::clone(&base), PathBuf::from("."));
        let ws_id = WorkspaceId::new("ws_gpu_double")?;
        observing.ensure_workspace(&WorkspaceRecord {
            workspace_id: ws_id.clone(),
            root_path: ".".to_owned(),
            config_version: CONFIG_SCHEMA_VERSION,
            created_at_ms: 1,
            updated_at_ms: 1,
        })?;
        let exp_id = ExperimentId::new("exp_double_gpu_01")?;
        observing.create_experiment(&NewExperiment {
            exp_id: exp_id.clone(),
            workspace_id: ws_id,
            name: "double_gpu".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 60,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 2,
        })?;
        assert_eq!(observing.get_experiment_gpu_policy(&exp_id)?, None);
        for policy in [
            GpuPolicy::Auto,
            GpuPolicy::None,
            GpuPolicy::Pin { index: 1 },
            GpuPolicy::MinVramMb { mb: 8192 },
        ] {
            observing.set_experiment_gpu_policy(&exp_id, Some(&policy))?;
            assert_eq!(observing.get_experiment_gpu_policy(&exp_id)?, Some(policy));
        }
        let invalid = GpuPolicy::MinVramMb { mb: 0 };
        assert_eq!(
            observing
                .set_experiment_gpu_policy(&exp_id, Some(&invalid))
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );
        assert_eq!(
            observing.get_experiment_gpu_policy(&exp_id)?,
            Some(GpuPolicy::MinVramMb { mb: 8192 })
        );
        observing.set_experiment_gpu_policy(&exp_id, None)?;
        assert_eq!(observing.get_experiment_gpu_policy(&exp_id)?, None);
        let missing = ExperimentId::new("exp_double_missing")?;
        assert_eq!(
            observing
                .get_experiment_gpu_policy(&missing)
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::NotFound)
        );
        assert_eq!(
            observing
                .set_experiment_gpu_policy(&missing, Some(&GpuPolicy::Auto))
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::NotFound)
        );
        assert_eq!(
            observing
                .set_experiment_gpu_policy(&missing, Some(&invalid))
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );
        Ok(())
    }
}
