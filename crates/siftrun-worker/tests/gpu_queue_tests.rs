use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::{Pin, pin};
use std::process::Stdio;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::Poll;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use siftrun_core::{
    ArtifactEntry, AuditSummary, CancelToken, Clock, CommandExecutor, CompressionStats,
    ControlAction, CoreError, DEFAULT_GUARD_NAN_PATIENCE, DEFAULT_GUARD_PATIENCE_STEPS,
    DEFAULT_GUARD_PLATEAU_EPSILON, EarlyStopGuard, EnvelopeStatus, ErrorCode, ExecOutcome,
    ExecRequest, ExecTargetKind, ExecTargetSpec, ExecTermination, ExpControlInput, ExpSubmitInput,
    ExperimentBrief, ExperimentEventRecord, ExperimentId, ExperimentRecord, ExperimentStatus,
    ExperimentStore, ExtractedMetric, GpuDevice, GpuInventory, GpuPolicy, GpuProbe, GuardGoal,
    GuardTrigger, LogChunkRecord, LogProcessor, LogStream, LogStreamSink, MAX_ENVELOPE_BYTES,
    MetricQuery, MetricRecord, NewExperiment, NewLogChunk, ProcessedLogChunk, RequestId,
    StatusCounts, StatusTransition, SystemClock, WorkspaceConfig, WorkspaceId, WorkspaceRecord,
    WorkspaceStatusInput,
};
use siftrun_worker::gpu_lease::GpuLeaseManager;
use siftrun_worker::{NoopPaperAuditor, WorkerConfig, WorkerRuntime, executors_from_iter};
use tokio::io::AsyncReadExt;
use tokio::sync::Notify;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "siftrun_gpu_queue_{label}_{}_{seq}_{nanos}",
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
        for _ in 0..10 {
            if !self.path.exists() || std::fs::remove_dir_all(&self.path).is_ok() {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

struct FakeClock {
    now_ms: AtomicI64,
}

impl FakeClock {
    fn new(start_ms: i64) -> Self {
        Self {
            now_ms: AtomicI64::new(start_ms),
        }
    }

    fn advance(&self, delta_ms: i64) {
        self.now_ms.fetch_add(delta_ms, Ordering::Relaxed);
    }
}

impl Clock for FakeClock {
    fn now_epoch_ms(&self) -> i64 {
        self.now_ms.load(Ordering::Relaxed)
    }
}

struct MockGpuProbe {
    inventory: Mutex<GpuInventory>,
    calls: AtomicU64,
}

impl MockGpuProbe {
    fn new(inventory: GpuInventory) -> Self {
        Self {
            inventory: Mutex::new(inventory),
            calls: AtomicU64::new(0),
        }
    }

    fn single_rtx_2080_ti() -> Self {
        Self::new(GpuInventory {
            devices: vec![GpuDevice {
                index: 0,
                uuid: "GPU-2080ti-0000-0000-0000-000000000001".to_owned(),
                name: "NVIDIA GeForce RTX 2080 Ti".to_owned(),
                vram_total_mb: 11_264,
                vram_free_mb: 10_240,
                utilization_pct: Some(4),
                temperature_c: Some(38),
            }],
            source: "nvidia-smi".to_owned(),
            probe_error: None,
        })
    }

    fn dual_gpu() -> Self {
        Self::new(GpuInventory {
            devices: vec![
                GpuDevice {
                    index: 0,
                    uuid: "GPU-dual-0000-0000-0000-000000000000".to_owned(),
                    name: "RTX A6000".to_owned(),
                    vram_total_mb: 49_152,
                    vram_free_mb: 46_000,
                    utilization_pct: Some(2),
                    temperature_c: Some(35),
                },
                GpuDevice {
                    index: 1,
                    uuid: "GPU-dual-0000-0000-0000-000000000001".to_owned(),
                    name: "RTX A6000".to_owned(),
                    vram_total_mb: 49_152,
                    vram_free_mb: 24_000,
                    utilization_pct: Some(5),
                    temperature_c: Some(37),
                },
            ],
            source: "nvidia-smi".to_owned(),
            probe_error: None,
        })
    }

    fn unavailable(reason: &str) -> Self {
        Self::new(GpuInventory::unavailable("none", reason))
    }

    fn call_count(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
}

impl GpuProbe for MockGpuProbe {
    fn probe(&self) -> Result<GpuInventory, CoreError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(lock_unpoisoned(&self.inventory).clone())
    }
}

#[derive(Default)]
struct TestStoreState {
    workspaces: HashMap<WorkspaceId, WorkspaceRecord>,
    experiments: BTreeMap<ExperimentId, ExperimentRecord>,
    idempotency: HashMap<(WorkspaceId, String), ExperimentId>,
    events: HashMap<ExperimentId, Vec<ExperimentEventRecord>>,
    chunks: HashMap<ExperimentId, Vec<LogChunkRecord>>,
    metrics: HashMap<ExperimentId, Vec<MetricRecord>>,
    audits: HashMap<ExperimentId, Vec<AuditSummary>>,
    experiment_guards: HashMap<ExperimentId, EarlyStopGuard>,
    gpu_policies: HashMap<ExperimentId, GpuPolicy>,
    next_event_id: i64,
    next_chunk_id: i64,
    next_metric_id: i64,
}

struct TestMemoryStore {
    state: Mutex<TestStoreState>,
}

impl TestMemoryStore {
    fn new() -> Self {
        Self {
            state: Mutex::new(TestStoreState {
                next_event_id: 1,
                next_chunk_id: 1,
                next_metric_id: 1,
                ..TestStoreState::default()
            }),
        }
    }
}

impl ExperimentStore for TestMemoryStore {
    fn ensure_workspace(&self, record: &WorkspaceRecord) -> Result<(), CoreError> {
        let mut guard = lock_unpoisoned(&self.state);
        guard
            .workspaces
            .insert(record.workspace_id.clone(), record.clone());
        Ok(())
    }

    fn create_experiment(&self, exp: &NewExperiment) -> Result<ExperimentRecord, CoreError> {
        let mut guard = lock_unpoisoned(&self.state);
        if let Some(ref key) = exp.idempotency_key {
            let key_pair = (exp.workspace_id.clone(), key.clone());
            if guard.idempotency.contains_key(&key_pair) {
                return Err(CoreError::StorageFailure(format!(
                    "duplicate idempotency_key: {key}"
                )));
            }
            guard.idempotency.insert(key_pair, exp.exp_id.clone());
        }
        let rec = ExperimentRecord {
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
        guard.experiments.insert(exp.exp_id.clone(), rec.clone());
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
        Ok(rec)
    }

    fn find_by_idempotency_key(
        &self,
        workspace_id: &WorkspaceId,
        key: &str,
    ) -> Result<Option<ExperimentRecord>, CoreError> {
        let guard = lock_unpoisoned(&self.state);
        let Some(exp_id) = guard
            .idempotency
            .get(&(workspace_id.clone(), key.to_owned()))
        else {
            return Ok(None);
        };
        Ok(guard.experiments.get(exp_id).cloned())
    }

    fn get_experiment(&self, exp_id: &ExperimentId) -> Result<Option<ExperimentRecord>, CoreError> {
        let guard = lock_unpoisoned(&self.state);
        Ok(guard.experiments.get(exp_id).cloned())
    }

    fn list_experiments(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<ExperimentBrief>, CoreError> {
        let guard = lock_unpoisoned(&self.state);
        let mut out: Vec<ExperimentBrief> = guard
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
        out.sort_by(|a, b| {
            b.updated_at_ms
                .cmp(&a.updated_at_ms)
                .then_with(|| b.exp_id.cmp(&a.exp_id))
        });
        out.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        Ok(out)
    }

    fn transition_status(
        &self,
        transition: &StatusTransition,
    ) -> Result<ExperimentRecord, CoreError> {
        let mut guard = lock_unpoisoned(&self.state);
        let current_status = guard
            .experiments
            .get(&transition.exp_id)
            .map(|rec| rec.status)
            .ok_or_else(|| {
                CoreError::NotFound(format!("experiment not found: {}", transition.exp_id))
            })?;
        if current_status != transition.expected_from
            || !current_status.can_transition_to(transition.to_status)
        {
            return Err(CoreError::InvalidStateTransition {
                from: current_status.to_string(),
                to: transition.to_status.to_string(),
                reason: "illegal state transition".to_owned(),
            });
        }
        let updated = {
            let rec = guard
                .experiments
                .get_mut(&transition.exp_id)
                .ok_or_else(|| {
                    CoreError::NotFound(format!("experiment not found: {}", transition.exp_id))
                })?;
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
        let mut guard = lock_unpoisoned(&self.state);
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
        let guard = lock_unpoisoned(&self.state);
        Ok(guard.events.get(exp_id).cloned().unwrap_or_default())
    }

    fn append_log_chunk(&self, chunk: &NewLogChunk) -> Result<LogChunkRecord, CoreError> {
        let mut guard = lock_unpoisoned(&self.state);
        let chunk_id = guard.next_chunk_id;
        guard.next_chunk_id += 1;
        let rec = LogChunkRecord {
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
            .push(rec.clone());
        Ok(rec)
    }

    fn search_logs_fts(
        &self,
        _exp_id: &ExperimentId,
        _query: &str,
        _stream: Option<LogStream>,
        _after_seq: Option<u64>,
        _limit: u32,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        Ok(Vec::new())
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
        let guard = lock_unpoisoned(&self.state);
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
            items = items.split_off(items.len().saturating_sub(max_items));
        } else {
            items.truncate(max_items);
        }
        Ok(items)
    }

    fn log_compression_stats(&self, exp_id: &ExperimentId) -> Result<CompressionStats, CoreError> {
        let guard = lock_unpoisoned(&self.state);
        let mut raw_bytes = 0u64;
        let mut compacted_bytes = 0u64;
        let mut has_fatal_trace = false;
        if let Some(chunks) = guard.chunks.get(exp_id) {
            for chunk in chunks {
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
        let mut guard = lock_unpoisoned(&self.state);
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
        let guard = lock_unpoisoned(&self.state);
        let mut items = guard
            .metrics
            .get(&query.exp_id)
            .cloned()
            .unwrap_or_default();
        items.truncate(usize::try_from(query.limit).unwrap_or(usize::MAX));
        Ok(items)
    }

    fn record_audit(
        &self,
        exp_id: &ExperimentId,
        summary: &AuditSummary,
        _created_at_ms: i64,
    ) -> Result<(), CoreError> {
        let mut guard = lock_unpoisoned(&self.state);
        guard
            .audits
            .entry(exp_id.clone())
            .or_default()
            .push(summary.clone());
        Ok(())
    }

    fn get_latest_audit(&self, exp_id: &ExperimentId) -> Result<Option<AuditSummary>, CoreError> {
        let guard = lock_unpoisoned(&self.state);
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
        let mut guard = lock_unpoisoned(&self.state);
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
        let guard = lock_unpoisoned(&self.state);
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

    fn list_queued_experiments(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<ExperimentRecord>, CoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let guard = lock_unpoisoned(&self.state);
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
        let mut state = lock_unpoisoned(&self.state);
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
        let state = lock_unpoisoned(&self.state);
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
        let mut guard = lock_unpoisoned(&self.state);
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
        let guard = lock_unpoisoned(&self.state);
        if !guard.experiments.contains_key(exp_id) {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        }
        Ok(guard.gpu_policies.get(exp_id).copied())
    }

    fn record_run_artifacts(
        &self,
        _exp_id: &ExperimentId,
        _entries: &[ArtifactEntry],
        _now_ms: i64,
    ) -> Result<(), CoreError> {
        Ok(())
    }

    fn list_run_artifacts(
        &self,
        _exp_id: &ExperimentId,
        _limit: u32,
    ) -> Result<Vec<ArtifactEntry>, CoreError> {
        Ok(Vec::new())
    }
}

struct SimpleLogProcessor;

impl LogProcessor for SimpleLogProcessor {
    fn process_chunk(&self, stream: LogStream, raw: &[u8]) -> ProcessedLogChunk {
        let text = String::from_utf8_lossy(raw).into_owned();
        let line_count = text.lines().count();
        let mut metrics = Vec::new();
        let mut current_step = None;
        for line in text.lines() {
            for token in line.split_whitespace() {
                if let Some((key, val)) = token.split_once('=') {
                    if key == "step" {
                        current_step = val.parse::<i64>().ok();
                    } else if matches!(key, "loss" | "total_loss" | "acc") {
                        let parsed = match val {
                            "NaN" | "nan" => Some(f64::NAN),
                            "inf" | "+inf" | "Infinity" => Some(f64::INFINITY),
                            "-inf" | "-Infinity" => Some(f64::NEG_INFINITY),
                            other => other.parse::<f64>().ok(),
                        };
                        if let Some(value) = parsed {
                            metrics.push(ExtractedMetric::from_f64(
                                key,
                                current_step,
                                Some(1),
                                value,
                                None,
                                false,
                            ));
                        }
                    }
                }
            }
        }
        ProcessedLogChunk {
            stream,
            compacted_bytes: text.len(),
            compacted_text: text,
            raw_bytes: raw.len(),
            raw_line_count: line_count,
            compacted_line_count: line_count,
            has_fatal_trace: false,
            extracted_metrics: metrics,
        }
    }
}

#[derive(Clone, Debug)]
struct ObservedExecution {
    exp_id: ExperimentId,
    cuda_visible: Option<String>,
    hip_visible: Option<String>,
    rocr_visible: Option<String>,
}

struct GateState {
    started_order: Vec<ObservedExecution>,
    gates: HashMap<String, Arc<Notify>>,
    released_tags: HashMap<String, bool>,
    fail_tags: HashMap<String, String>,
    started_notify: Arc<Notify>,
}

struct GatedRecordingExecutor {
    active_count: AtomicUsize,
    max_concurrent: AtomicUsize,
    invocations: AtomicU64,
    state: Mutex<GateState>,
}

impl GatedRecordingExecutor {
    fn new() -> Self {
        Self {
            active_count: AtomicUsize::new(0),
            max_concurrent: AtomicUsize::new(0),
            invocations: AtomicU64::new(0),
            state: Mutex::new(GateState {
                started_order: Vec::new(),
                gates: HashMap::new(),
                released_tags: HashMap::new(),
                fail_tags: HashMap::new(),
                started_notify: Arc::new(Notify::new()),
            }),
        }
    }

    fn hold_tag(&self, tag: &str) {
        let mut guard = lock_unpoisoned(&self.state);
        guard
            .gates
            .entry(tag.to_owned())
            .or_insert_with(|| Arc::new(Notify::new()));
        guard.released_tags.insert(tag.to_owned(), false);
    }

    fn release_tag(&self, tag: &str) {
        let notify = {
            let mut guard = lock_unpoisoned(&self.state);
            guard.released_tags.insert(tag.to_owned(), true);
            guard.gates.get(tag).cloned()
        };
        if let Some(gate) = notify {
            gate.notify_waiters();
        }
    }

    fn fail_tag_with_error(&self, tag: &str, err: &str) {
        let mut guard = lock_unpoisoned(&self.state);
        guard.fail_tags.insert(tag.to_owned(), err.to_owned());
    }

    async fn wait_until_started_count(&self, expected: usize) -> Result<(), Box<dyn Error>> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let (count, notify) = {
                let guard = lock_unpoisoned(&self.state);
                (guard.started_order.len(), Arc::clone(&guard.started_notify))
            };
            if count >= expected {
                return Ok(());
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return Err(format!(
                    "timed out waiting for {expected} executions to start; saw {count}"
                )
                .into());
            }
            let _ =
                tokio::time::timeout(remaining.min(Duration::from_millis(50)), notify.notified())
                    .await;
        }
    }

    fn observed(&self) -> Vec<ObservedExecution> {
        lock_unpoisoned(&self.state).started_order.clone()
    }

    fn max_concurrent(&self) -> usize {
        self.max_concurrent.load(Ordering::Acquire)
    }

    fn invocation_count(&self) -> u64 {
        self.invocations.load(Ordering::Acquire)
    }
}

impl CommandExecutor for GatedRecordingExecutor {
    fn target_kind(&self) -> ExecTargetKind {
        ExecTargetKind::Local
    }

    fn execute<'a>(
        &'a self,
        request: &'a ExecRequest,
        cancel: CancelToken,
        sink: Arc<dyn LogStreamSink>,
    ) -> Pin<Box<dyn Future<Output = Result<ExecOutcome, CoreError>> + Send + 'a>> {
        self.invocations.fetch_add(1, Ordering::AcqRel);
        let tag = request
            .command
            .get(1)
            .cloned()
            .unwrap_or_else(|| request.exp_id.as_str().to_owned());
        let observed = ObservedExecution {
            exp_id: request.exp_id.clone(),
            cuda_visible: request.env.get("CUDA_VISIBLE_DEVICES").cloned(),
            hip_visible: request.env.get("HIP_VISIBLE_DEVICES").cloned(),
            rocr_visible: request.env.get("ROCR_VISIBLE_DEVICES").cloned(),
        };
        Box::pin(async move {
            let current = self.active_count.fetch_add(1, Ordering::AcqRel) + 1;
            self.max_concurrent.fetch_max(current, Ordering::AcqRel);

            let (gate, fail_msg) = {
                let mut guard = lock_unpoisoned(&self.state);
                guard.started_order.push(observed.clone());
                guard.started_notify.notify_waiters();
                let gate = guard.gates.get(&tag).cloned();
                let fail_msg = guard.fail_tags.get(&tag).cloned();
                (gate, fail_msg)
            };

            sink.on_pid(std::process::id());
            let line = format!(
                "step=1 loss=0.25 cuda={}\n",
                observed.cuda_visible.as_deref().unwrap_or("none")
            );
            sink.on_chunk(LogStream::Stdout, line.as_bytes());

            if let Some(gate_notify) = gate {
                loop {
                    let already_released = {
                        let guard = lock_unpoisoned(&self.state);
                        guard.released_tags.get(&tag).copied().unwrap_or(false)
                    };
                    if already_released || cancel.is_cancelled() {
                        break;
                    }
                    let notified = gate_notify.notified();
                    let _ = tokio::time::timeout(Duration::from_millis(20), notified).await;
                }
            }

            self.active_count.fetch_sub(1, Ordering::AcqRel);

            if cancel.is_cancelled() {
                return Ok(ExecOutcome {
                    exit_code: None,
                    os_pid: Some(std::process::id()),
                    termination: ExecTermination::Cancelled,
                    duration_ms: 5,
                });
            }
            if let Some(message) = fail_msg {
                return Err(CoreError::ExecutionFailure(message));
            }
            Ok(ExecOutcome {
                exit_code: Some(0),
                os_pid: Some(std::process::id()),
                termination: ExecTermination::Completed,
                duration_ms: 5,
            })
        })
    }
}

fn build_rt() -> Result<tokio::runtime::Runtime, Box<dyn Error>> {
    Ok(tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?)
}

fn make_worker(
    ws_root: &Path,
    store: Arc<TestMemoryStore>,
    executor: Arc<GatedRecordingExecutor>,
    clock: Arc<FakeClock>,
    probe: Arc<dyn GpuProbe>,
) -> Result<WorkerRuntime, Box<dyn Error>> {
    let ws_cfg = WorkspaceConfig::default_for_workspace(WorkspaceId::new("gpu_ws")?);
    let worker_cfg = WorkerConfig::from_workspace(ws_root.to_path_buf(), ws_cfg);
    let executors = executors_from_iter([executor as Arc<dyn CommandExecutor>]);
    Ok(WorkerRuntime::new(
        store as Arc<dyn ExperimentStore>,
        executors,
        Arc::new(SimpleLogProcessor),
        Arc::new(NoopPaperAuditor),
        clock as Arc<dyn Clock>,
        worker_cfg,
    )?
    .with_gpu_probe(probe))
}

fn gpu_submit_input(
    name: &str,
    tag: &str,
    policy: Option<GpuPolicy>,
    env: BTreeMap<String, String>,
    wait_secs: Option<u64>,
) -> ExpSubmitInput {
    ExpSubmitInput {
        name: name.to_owned(),
        command: vec!["python".to_owned(), tag.to_owned()],
        cwd_rel: Some(".".to_owned()),
        env,
        target: ExecTargetSpec::Local,
        timeout_secs: Some(60),
        run_audit: Some(false),
        idempotency_key: None,
        wait_secs,
        capture_artifacts: None,
        guard: None,
        gpu_policy: policy,
    }
}

fn find_python_binary() -> Option<String> {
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

async fn kill_and_reap_child(child: &mut tokio::process::Child, fallback_pid: Option<u32>) {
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
        tokio::time::sleep(Duration::from_millis(120)).await;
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

struct RecordingSubprocessExecutor {
    active_count: AtomicUsize,
    max_concurrent: AtomicUsize,
    observed: Mutex<Vec<ObservedExecution>>,
}

impl RecordingSubprocessExecutor {
    fn new() -> Self {
        Self {
            active_count: AtomicUsize::new(0),
            max_concurrent: AtomicUsize::new(0),
            observed: Mutex::new(Vec::new()),
        }
    }

    fn observed(&self) -> Vec<ObservedExecution> {
        lock_unpoisoned(&self.observed).clone()
    }

    fn max_concurrent(&self) -> usize {
        self.max_concurrent.load(Ordering::Acquire)
    }
}

impl CommandExecutor for RecordingSubprocessExecutor {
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
            let current = self.active_count.fetch_add(1, Ordering::AcqRel) + 1;
            self.max_concurrent.fetch_max(current, Ordering::AcqRel);
            {
                let mut guard = lock_unpoisoned(&self.observed);
                guard.push(ObservedExecution {
                    exp_id: request.exp_id.clone(),
                    cuda_visible: request.env.get("CUDA_VISIBLE_DEVICES").cloned(),
                    hip_visible: request.env.get("HIP_VISIBLE_DEVICES").cloned(),
                    rocr_visible: request.env.get("ROCR_VISIBLE_DEVICES").cloned(),
                });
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
            let mut child = match cmd.spawn() {
                Ok(child) => child,
                Err(err) => {
                    self.active_count.fetch_sub(1, Ordering::AcqRel);
                    return Err(CoreError::ExecutionFailure(format!("spawn failed: {err}")));
                }
            };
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
                    kill_and_reap_child(&mut child, os_pid).await;
                    self.active_count.fetch_sub(1, Ordering::AcqRel);
                    return Err(CoreError::ExecutionFailure(format!("wait failed: {err}")));
                }
                WaitOutcome::Cancelled => {
                    kill_and_reap_child(&mut child, os_pid).await;
                    (ExecTermination::Cancelled, None, Duration::from_millis(250))
                }
                WaitOutcome::TimedOut => {
                    kill_and_reap_child(&mut child, os_pid).await;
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

            self.active_count.fetch_sub(1, Ordering::AcqRel);
            Ok(ExecOutcome {
                exit_code,
                os_pid,
                termination,
                duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            })
        })
    }
}

fn count_lock_files(ws_root: &Path) -> Result<usize, Box<dyn Error>> {
    let locks_dir = ws_root.join(".siftrun").join("locks");
    if !locks_dir.exists() {
        return Ok(0);
    }
    let mut count = 0usize;
    for entry in std::fs::read_dir(&locks_dir)? {
        let entry = entry?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.ends_with(".lock"))
        {
            count += 1;
        }
    }
    Ok(count)
}

async fn wait_for_terminal_record(
    store: &TestMemoryStore,
    exp_id: &ExperimentId,
    timeout: Duration,
) -> Result<ExperimentRecord, Box<dyn Error>> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if let Some(rec) = store.get_experiment(exp_id)?
            && rec.status.is_terminal()
        {
            return Ok(rec);
        }
        if tokio::time::Instant::now() >= deadline {
            let last = store.get_experiment(exp_id)?.map(|rec| rec.status);
            return Err(format!(
                "timed out waiting for {exp_id} to reach terminal status; last={last:?}"
            )
            .into());
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
}

#[test]
fn r5_three_seed_contention_prevention_auto_pins_and_promotes_fifo() -> Result<(), Box<dyn Error>> {
    let rt = build_rt()?;
    let ws = TempWorkspace::new("r5_3seed")?;
    let store = Arc::new(TestMemoryStore::new());
    let executor = Arc::new(GatedRecordingExecutor::new());
    executor.hold_tag("seed_1");
    executor.hold_tag("seed_2");
    executor.hold_tag("seed_3");
    let clock = Arc::new(FakeClock::new(1_700_000_000_000));
    let probe = Arc::new(MockGpuProbe::single_rtx_2080_ti());
    let worker = make_worker(
        ws.path(),
        Arc::clone(&store),
        Arc::clone(&executor),
        Arc::clone(&clock),
        probe,
    )?;

    rt.block_on(async {
        let sub1 = worker
            .submit_experiment(
                RequestId::new("req_seed_1")?,
                gpu_submit_input(
                    "seed_1",
                    "seed_1",
                    Some(GpuPolicy::Auto),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await;
        assert_eq!(sub1.status, EnvelopeStatus::Ok);
        let d1 = sub1.data.ok_or("missing seed_1 data")?;
        assert_eq!(d1.status, ExperimentStatus::Running);
        assert_eq!(d1.queue_position, None);
        let lease1 = d1.gpu_lease.ok_or("expected gpu_lease on seed_1")?;
        assert_eq!(lease1.gpu_index, 0);
        executor.wait_until_started_count(1).await?;

        clock.advance(10);
        let sub2 = worker
            .submit_experiment(
                RequestId::new("req_seed_2")?,
                gpu_submit_input(
                    "seed_2",
                    "seed_2",
                    Some(GpuPolicy::Auto),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await;
        assert_eq!(sub2.status, EnvelopeStatus::Ok);
        let d2 = sub2.data.ok_or("missing seed_2 data")?;
        assert_eq!(d2.status, ExperimentStatus::Queued);
        assert_eq!(d2.queue_position, Some(1));
        assert!(d2.gpu_lease.is_none());
        assert!(d2.next_hint.contains("queue"));

        clock.advance(10);
        let sub3 = worker
            .submit_experiment(
                RequestId::new("req_seed_3")?,
                gpu_submit_input(
                    "seed_3",
                    "seed_3",
                    Some(GpuPolicy::Auto),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await;
        assert_eq!(sub3.status, EnvelopeStatus::Ok);
        let d3 = sub3.data.ok_or("missing seed_3 data")?;
        assert_eq!(d3.status, ExperimentStatus::Queued);
        assert_eq!(d3.queue_position, Some(2));
        assert!(d3.gpu_lease.is_none());

        let status1 = worker
            .control_experiment(
                RequestId::new("req_status_1")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(d1.exp_id.clone()),
                    reason: None,
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(status1.status, EnvelopeStatus::Ok);
        assert_eq!(
            status1.data.and_then(|d| d.gpu_lease).map(|l| l.gpu_index),
            Some(0)
        );
        assert_eq!(count_lock_files(ws.path())?, 1);

        executor.release_tag("seed_1");
        let rec1 = worker.wait_for_experiment(&d1.exp_id).await?;
        assert_eq!(rec1.status, ExperimentStatus::Succeeded);

        executor.wait_until_started_count(2).await?;
        let obs_after_2 = executor.observed();
        assert_eq!(obs_after_2[1].exp_id, d2.exp_id);
        assert_eq!(obs_after_2[1].cuda_visible.as_deref(), Some("0"));
        assert_eq!(obs_after_2[1].hip_visible.as_deref(), Some("0"));
        assert_eq!(obs_after_2[1].rocr_visible.as_deref(), Some("0"));

        executor.release_tag("seed_2");
        let rec2 = wait_for_terminal_record(&store, &d2.exp_id, Duration::from_secs(5)).await?;
        assert_eq!(rec2.status, ExperimentStatus::Succeeded);

        executor.wait_until_started_count(3).await?;
        let obs_after_3 = executor.observed();
        assert_eq!(obs_after_3[2].exp_id, d3.exp_id);
        assert_eq!(obs_after_3[2].cuda_visible.as_deref(), Some("0"));

        executor.release_tag("seed_3");
        let rec3 = wait_for_terminal_record(&store, &d3.exp_id, Duration::from_secs(5)).await?;
        assert_eq!(rec3.status, ExperimentStatus::Succeeded);
        let _ = worker.wait_for_experiment(&d3.exp_id).await?;

        let all_obs = executor.observed();
        assert_eq!(all_obs.len(), 3);
        assert_eq!(all_obs[0].exp_id, d1.exp_id);
        assert_eq!(all_obs[0].cuda_visible.as_deref(), Some("0"));
        assert_eq!(all_obs[0].hip_visible.as_deref(), Some("0"));
        assert_eq!(all_obs[0].rocr_visible.as_deref(), Some("0"));
        assert_eq!(all_obs[1].exp_id, d2.exp_id);
        assert_eq!(all_obs[2].exp_id, d3.exp_id);
        assert_eq!(executor.max_concurrent(), 1);
        assert_eq!(count_lock_files(ws.path())?, 0);

        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn cancel_queued_run_transitions_without_spawning_and_advances_fifo_queue()
-> Result<(), Box<dyn Error>> {
    let rt = build_rt()?;
    let ws = TempWorkspace::new("cancel_queued")?;
    let store = Arc::new(TestMemoryStore::new());
    let executor = Arc::new(GatedRecordingExecutor::new());
    executor.hold_tag("run_1");
    executor.hold_tag("run_3");
    let clock = Arc::new(FakeClock::new(1_700_000_010_000));
    let probe = Arc::new(MockGpuProbe::single_rtx_2080_ti());
    let worker = make_worker(
        ws.path(),
        Arc::clone(&store),
        Arc::clone(&executor),
        Arc::clone(&clock),
        probe,
    )?;

    rt.block_on(async {
        let d1 = worker
            .submit_experiment(
                RequestId::new("req_cq_1")?,
                gpu_submit_input(
                    "run_1",
                    "run_1",
                    Some(GpuPolicy::Auto),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await
            .data
            .ok_or("missing run_1")?;
        executor.wait_until_started_count(1).await?;

        clock.advance(10);
        let d2 = worker
            .submit_experiment(
                RequestId::new("req_cq_2")?,
                gpu_submit_input(
                    "run_2",
                    "run_2",
                    Some(GpuPolicy::Auto),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await
            .data
            .ok_or("missing run_2")?;
        assert_eq!(d2.status, ExperimentStatus::Queued);
        assert_eq!(d2.queue_position, Some(1));

        clock.advance(10);
        let d3 = worker
            .submit_experiment(
                RequestId::new("req_cq_3")?,
                gpu_submit_input(
                    "run_3",
                    "run_3",
                    Some(GpuPolicy::Auto),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await
            .data
            .ok_or("missing run_3")?;
        assert_eq!(d3.status, ExperimentStatus::Queued);
        assert_eq!(d3.queue_position, Some(2));

        let cancel_env = worker
            .control_experiment(
                RequestId::new("req_cq_cancel_2")?,
                ExpControlInput {
                    action: ControlAction::Cancel,
                    exp_id: Some(d2.exp_id.clone()),
                    reason: Some("skip_seed_2".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(cancel_env.status, EnvelopeStatus::Ok);
        let cancel_data = cancel_env.data.ok_or("missing cancel data")?;
        assert_eq!(cancel_data.previous_status, Some(ExperimentStatus::Queued));
        assert_eq!(
            cancel_data.current_status,
            Some(ExperimentStatus::Cancelled)
        );

        let queue_env = worker
            .control_experiment(
                RequestId::new("req_cq_queue")?,
                ExpControlInput {
                    action: ControlAction::Queue,
                    exp_id: None,
                    reason: None,
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(queue_env.status, EnvelopeStatus::Ok);
        let queue = queue_env
            .data
            .and_then(|d| d.queue)
            .ok_or("missing queue snapshot")?;
        assert_eq!(queue.running_leases.len(), 1);
        assert_eq!(queue.running_leases[0].exp_id, d1.exp_id);
        assert_eq!(queue.queued.len(), 1);
        assert_eq!(queue.queued[0].exp_id, d3.exp_id);
        assert_eq!(queue.queued[0].queue_position, 1);

        executor.release_tag("run_1");
        let rec1 = worker.wait_for_experiment(&d1.exp_id).await?;
        assert_eq!(rec1.status, ExperimentStatus::Succeeded);

        executor.wait_until_started_count(2).await?;
        executor.release_tag("run_3");
        let rec3 = wait_for_terminal_record(&store, &d3.exp_id, Duration::from_secs(5)).await?;
        assert_eq!(rec3.status, ExperimentStatus::Succeeded);
        let _ = worker.wait_for_experiment(&d3.exp_id).await?;

        let obs = executor.observed();
        let ran_ids: Vec<ExperimentId> = obs.into_iter().map(|o| o.exp_id).collect();
        assert_eq!(ran_ids, vec![d1.exp_id, d3.exp_id]);
        assert_eq!(
            store.get_experiment(&d2.exp_id)?.map(|r| r.status),
            Some(ExperimentStatus::Cancelled)
        );
        assert_eq!(count_lock_files(ws.path())?, 0);

        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn conflicting_gpu_env_vars_are_rejected_before_db_row_creation() -> Result<(), Box<dyn Error>> {
    let rt = build_rt()?;
    let ws = TempWorkspace::new("env_conflict")?;
    let store = Arc::new(TestMemoryStore::new());
    let executor = Arc::new(GatedRecordingExecutor::new());
    let clock = Arc::new(FakeClock::new(1_700_000_020_000));
    let probe = Arc::new(MockGpuProbe::single_rtx_2080_ti());
    let worker = make_worker(
        ws.path(),
        Arc::clone(&store),
        Arc::clone(&executor),
        clock,
        probe,
    )?;

    rt.block_on(async {
        let ws_id = WorkspaceId::new("gpu_ws")?;
        for (idx, env_key) in [
            "CUDA_VISIBLE_DEVICES",
            "cuda_visible_devices",
            "HIP_VISIBLE_DEVICES",
            "hip_visible_devices",
            "ROCR_VISIBLE_DEVICES",
            "rocr_visible_devices",
        ]
        .iter()
        .enumerate()
        {
            let mut env = BTreeMap::new();
            env.insert((*env_key).to_owned(), "0".to_owned());
            let resp = worker
                .submit_experiment(
                    RequestId::new(format!("req_conflict_{idx}"))?,
                    gpu_submit_input("conflict_run", "conflict", Some(GpuPolicy::Auto), env, None),
                )
                .await;
            assert_eq!(resp.status, EnvelopeStatus::Error);
            assert!(resp.data.is_none());
            assert_eq!(
                resp.error.as_ref().map(|e| e.code),
                Some(ErrorCode::InvalidInput)
            );
        }

        assert!(store.list_experiments(&ws_id, 50)?.is_empty());
        assert_eq!(executor.invocation_count(), 0);
        assert_eq!(count_lock_files(ws.path())?, 0);

        let mut allowed_env = BTreeMap::new();
        allowed_env.insert("CUDA_VISIBLE_DEVICES".to_owned(), "0".to_owned());
        let ok_resp = worker
            .submit_experiment(
                RequestId::new("req_none_policy_ok")?,
                gpu_submit_input(
                    "manual_gpu_env",
                    "manual",
                    Some(GpuPolicy::None),
                    allowed_env,
                    Some(5),
                ),
            )
            .await;
        assert_eq!(ok_resp.status, EnvelopeStatus::Ok);
        let data = ok_resp.data.ok_or("missing manual run data")?;
        assert_eq!(data.status, ExperimentStatus::Succeeded);
        assert_eq!(executor.invocation_count(), 1);

        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn degraded_no_gpu_runs_cpu_fallback_without_injecting_gpu_env() -> Result<(), Box<dyn Error>> {
    let rt = build_rt()?;
    let ws = TempWorkspace::new("degraded_no_gpu")?;
    let store = Arc::new(TestMemoryStore::new());
    let executor = Arc::new(GatedRecordingExecutor::new());
    let clock = Arc::new(FakeClock::new(1_700_000_030_000));
    let probe = Arc::new(MockGpuProbe::unavailable("nvidia-smi not found"));
    let worker = make_worker(
        ws.path(),
        Arc::clone(&store),
        Arc::clone(&executor),
        clock,
        probe,
    )?;

    rt.block_on(async {
        let resp = worker
            .submit_experiment(
                RequestId::new("req_degraded_cpu")?,
                gpu_submit_input(
                    "cpu_fallback",
                    "cpu_fallback",
                    Some(GpuPolicy::Auto),
                    BTreeMap::new(),
                    Some(5),
                ),
            )
            .await;
        assert_eq!(resp.status, EnvelopeStatus::Degraded);
        let data = resp.data.ok_or("missing degraded submit data")?;
        assert_eq!(data.status, ExperimentStatus::Succeeded);
        assert!(data.gpu_lease.is_none());
        assert!(data.queue_position.is_none());
        assert!(data.next_hint.contains("degraded"));

        let obs = executor.observed();
        assert_eq!(obs.len(), 1);
        assert_eq!(obs[0].cuda_visible, None);
        assert_eq!(obs[0].hip_visible, None);
        assert_eq!(obs[0].rocr_visible, None);
        assert_eq!(count_lock_files(ws.path())?, 0);

        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn insufficient_vram_fails_fast_with_resource_busy_and_leaves_zero_queued()
-> Result<(), Box<dyn Error>> {
    let rt = build_rt()?;
    let ws = TempWorkspace::new("insufficient_vram")?;
    let store = Arc::new(TestMemoryStore::new());
    let executor = Arc::new(GatedRecordingExecutor::new());
    let clock = Arc::new(FakeClock::new(1_700_000_040_000));
    let probe = Arc::new(MockGpuProbe::single_rtx_2080_ti());
    let worker = make_worker(
        ws.path(),
        Arc::clone(&store),
        Arc::clone(&executor),
        clock,
        probe,
    )?;

    rt.block_on(async {
        let ws_id = WorkspaceId::new("gpu_ws")?;
        let resp = worker
            .submit_experiment(
                RequestId::new("req_vram_80g")?,
                gpu_submit_input(
                    "too_big_model",
                    "too_big",
                    Some(GpuPolicy::MinVramMb { mb: 80_000 }),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await;
        assert_eq!(resp.status, EnvelopeStatus::Error);
        assert!(resp.data.is_none());
        let err = resp.error.ok_or("expected ResourceBusy error")?;
        assert_eq!(err.code, ErrorCode::ResourceBusy);
        assert!(err.message.contains("80000"));
        assert!(err.message.contains("11264"));

        assert!(store.list_queued_experiments(&ws_id, 20)?.is_empty());
        let all = store.list_experiments(&ws_id, 20)?;
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].status, ExperimentStatus::Cancelled);
        assert_eq!(executor.invocation_count(), 0);
        assert_eq!(count_lock_files(ws.path())?, 0);

        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn workspace_status_gpu_live_caches_for_two_seconds_and_is_read_only() -> Result<(), Box<dyn Error>>
{
    let rt = build_rt()?;
    let ws = TempWorkspace::new("ws_gpu_live_cache")?;
    let store = Arc::new(TestMemoryStore::new());
    let executor = Arc::new(GatedRecordingExecutor::new());
    let clock = Arc::new(FakeClock::new(1_700_000_050_000));
    let probe = Arc::new(MockGpuProbe::single_rtx_2080_ti());
    let worker = make_worker(
        ws.path(),
        store,
        executor,
        Arc::clone(&clock),
        Arc::clone(&probe) as Arc<dyn GpuProbe>,
    )?;

    rt.block_on(async {
        let omitted = worker
            .workspace_status(
                RequestId::new("req_ws_omitted")?,
                WorkspaceStatusInput::default(),
            )
            .await;
        assert_eq!(omitted.status, EnvelopeStatus::Ok);
        assert!(omitted.data.ok_or("missing data")?.gpu_live.is_none());
        assert_eq!(probe.call_count(), 0);

        let first_json = worker
            .workspace_status_json(
                RequestId::new("req_ws_live_1")?,
                WorkspaceStatusInput {
                    include_gpu_live: Some(true),
                    ..WorkspaceStatusInput::default()
                },
            )
            .await;
        assert!(first_json.len() <= MAX_ENVELOPE_BYTES);
        let first_parsed: serde_json::Value = serde_json::from_str(first_json.as_str())?;
        assert_eq!(first_parsed["data"]["gpu_live"]["source"], "nvidia-smi");
        assert_eq!(first_parsed["data"]["gpu_live"]["devices"][0]["index"], 0);
        assert_eq!(probe.call_count(), 1);

        clock.advance(1_500);
        let second = worker
            .workspace_status(
                RequestId::new("req_ws_live_2")?,
                WorkspaceStatusInput {
                    include_gpu_live: Some(true),
                    ..WorkspaceStatusInput::default()
                },
            )
            .await;
        assert_eq!(second.status, EnvelopeStatus::Ok);
        assert!(second.data.ok_or("missing cached data")?.gpu_live.is_some());
        assert_eq!(probe.call_count(), 1);

        clock.advance(500);
        let third = worker
            .workspace_status(
                RequestId::new("req_ws_live_3")?,
                WorkspaceStatusInput {
                    include_gpu_live: Some(true),
                    ..WorkspaceStatusInput::default()
                },
            )
            .await;
        assert_eq!(third.status, EnvelopeStatus::Ok);
        assert!(
            third
                .data
                .ok_or("missing refreshed data")?
                .gpu_live
                .is_some()
        );
        assert_eq!(probe.call_count(), 2);

        assert!(!ws.path().join(".siftrun").join("locks").exists());
        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn exp_control_queue_returns_accurate_snapshot_and_promotes_after_expiry()
-> Result<(), Box<dyn Error>> {
    let rt = build_rt()?;
    let ws = TempWorkspace::new("control_queue")?;
    let store = Arc::new(TestMemoryStore::new());
    let executor = Arc::new(GatedRecordingExecutor::new());
    executor.hold_tag("holder");
    executor.hold_tag("waiter_a");
    let clock = Arc::new(FakeClock::new(1_700_000_060_000));
    let probe = Arc::new(MockGpuProbe::single_rtx_2080_ti());
    let worker = make_worker(
        ws.path(),
        Arc::clone(&store),
        Arc::clone(&executor),
        Arc::clone(&clock),
        probe,
    )?;

    rt.block_on(async {
        let holder = worker
            .submit_experiment(
                RequestId::new("req_q_holder")?,
                gpu_submit_input(
                    "holder",
                    "holder",
                    Some(GpuPolicy::Auto),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await
            .data
            .ok_or("missing holder")?;
        executor.wait_until_started_count(1).await?;

        clock.advance(10);
        let waiter_a = worker
            .submit_experiment(
                RequestId::new("req_q_wa")?,
                gpu_submit_input(
                    "waiter_a",
                    "waiter_a",
                    Some(GpuPolicy::Auto),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await
            .data
            .ok_or("missing waiter_a")?;

        clock.advance(10);
        let waiter_b = worker
            .submit_experiment(
                RequestId::new("req_q_wb")?,
                gpu_submit_input(
                    "waiter_b",
                    "waiter_b",
                    Some(GpuPolicy::Pin { index: 0 }),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await
            .data
            .ok_or("missing waiter_b")?;

        let snap_json = worker
            .control_experiment_json(
                RequestId::new("req_q_snap")?,
                ExpControlInput {
                    action: ControlAction::Queue,
                    exp_id: None,
                    reason: None,
                    wait_secs: None,
                },
            )
            .await;
        assert!(snap_json.len() <= MAX_ENVELOPE_BYTES);
        let snap_env: siftrun_core::ResponseEnvelope<siftrun_core::ExpControlData> =
            serde_json::from_str(snap_json.as_str())?;
        assert_eq!(snap_env.status, EnvelopeStatus::Ok);
        let snap = snap_env
            .data
            .and_then(|d| d.queue)
            .ok_or("missing queue snapshot")?;
        assert_eq!(snap.running_leases.len(), 1);
        assert_eq!(snap.running_leases[0].exp_id, holder.exp_id);
        assert_eq!(snap.queued.len(), 2);
        assert_eq!(snap.queued[0].exp_id, waiter_a.exp_id);
        assert_eq!(snap.queued[0].queue_position, 1);
        assert_eq!(snap.queued[0].gpu_policy, Some(GpuPolicy::Auto));
        assert_eq!(snap.queued[1].exp_id, waiter_b.exp_id);
        assert_eq!(snap.queued[1].queue_position, 2);
        assert_eq!(snap.queued[1].gpu_policy, Some(GpuPolicy::Pin { index: 0 }));
        assert!(snap.promoted.is_empty());

        executor.release_tag("holder");
        let _ = worker.wait_for_experiment(&holder.exp_id).await?;
        executor.wait_until_started_count(2).await?;
        executor.release_tag("waiter_a");
        let _ = wait_for_terminal_record(&store, &waiter_b.exp_id, Duration::from_secs(5)).await?;
        let _ = worker.wait_for_experiment(&waiter_b.exp_id).await?;
        assert_eq!(count_lock_files(ws.path())?, 0);

        let expired_holder = ExperimentId::new("exp_q_expired_holder")?;
        store.create_experiment(&NewExperiment {
            exp_id: expired_holder.clone(),
            workspace_id: WorkspaceId::new("gpu_ws")?,
            name: "expired_holder".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "expired.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 60,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: clock.now_epoch_ms(),
        })?;
        store.transition_status(&StatusTransition {
            exp_id: expired_holder.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Running,
            reason: "pre_expiry".to_owned(),
            exit_code: None,
            os_pid: Some(777_777),
            now_ms: clock.now_epoch_ms(),
        })?;
        let lease_mgr = GpuLeaseManager::new(ws.path());
        let inv = MockGpuProbe::single_rtx_2080_ti().probe()?;
        let _ = lease_mgr.acquire_for_policy(
            &GpuPolicy::Auto,
            &inv,
            &expired_holder,
            777_777,
            clock.now_epoch_ms(),
            |_| false,
        )?;
        clock.advance(10);
        let waiter_c = worker
            .submit_experiment(
                RequestId::new("req_q_wc")?,
                gpu_submit_input(
                    "waiter_c",
                    "waiter_c",
                    Some(GpuPolicy::Auto),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await
            .data
            .ok_or("missing waiter_c")?;
        assert_eq!(waiter_c.status, ExperimentStatus::Queued);
        assert_eq!(waiter_c.queue_position, Some(1));

        clock.advance(siftrun_core::GPU_LEASE_TTL_MS + 1_000);
        let promoted_env = worker
            .control_experiment(
                RequestId::new("req_q_promote")?,
                ExpControlInput {
                    action: ControlAction::Queue,
                    exp_id: None,
                    reason: None,
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(promoted_env.status, EnvelopeStatus::Ok);
        let promoted_snap = promoted_env
            .data
            .and_then(|d| d.queue)
            .ok_or("missing promoted queue snapshot")?;
        assert_eq!(promoted_snap.promoted, vec![waiter_c.exp_id.clone()]);
        assert!(promoted_snap.queued.is_empty());

        let finished_c =
            wait_for_terminal_record(&store, &waiter_c.exp_id, Duration::from_secs(5)).await?;
        assert_eq!(finished_c.status, ExperimentStatus::Succeeded);
        let _ = worker.wait_for_experiment(&waiter_c.exp_id).await?;
        assert_eq!(count_lock_files(ws.path())?, 0);

        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn recover_orphans_reclaims_stale_lease_and_promotes_queued_waiter() -> Result<(), Box<dyn Error>> {
    let rt = build_rt()?;
    let ws = TempWorkspace::new("recover_orphans_gpu")?;
    let store = Arc::new(TestMemoryStore::new());
    let executor = Arc::new(GatedRecordingExecutor::new());
    let clock = Arc::new(FakeClock::new(1_700_000_070_000));
    let probe = Arc::new(MockGpuProbe::single_rtx_2080_ti());
    let worker = make_worker(
        ws.path(),
        Arc::clone(&store),
        Arc::clone(&executor),
        Arc::clone(&clock),
        Arc::clone(&probe) as Arc<dyn GpuProbe>,
    )?;

    let stale_id = ExperimentId::new("exp_orphan_gpu_holder")?;
    store.create_experiment(&NewExperiment {
        exp_id: stale_id.clone(),
        workspace_id: WorkspaceId::new("gpu_ws")?,
        name: "stale_holder".to_owned(),
        idempotency_key: None,
        command: vec!["python".to_owned(), "stale.py".to_owned()],
        cwd_rel: ".".to_owned(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 60,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms: 1_700_000_069_000,
    })?;
    store.transition_status(&StatusTransition {
        exp_id: stale_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Running,
        reason: "pre_crash".to_owned(),
        exit_code: None,
        os_pid: Some(999_999),
        now_ms: 1_700_000_069_500,
    })?;
    let lease_mgr = GpuLeaseManager::new(ws.path());
    let inv = probe.probe()?;
    let stale_acq = lease_mgr.acquire_for_policy(
        &GpuPolicy::Auto,
        &inv,
        &stale_id,
        999_999,
        clock.now_epoch_ms(),
        |_| false,
    )?;
    assert!(matches!(
        stale_acq,
        siftrun_worker::gpu_lease::GpuLeaseAcquisition::Acquired(_)
    ));
    assert_eq!(count_lock_files(ws.path())?, 1);

    rt.block_on(async {
        let waiter = worker
            .submit_experiment(
                RequestId::new("req_orphan_waiter")?,
                gpu_submit_input(
                    "waiter_after_orphan",
                    "waiter_after_orphan",
                    Some(GpuPolicy::Auto),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await
            .data
            .ok_or("missing waiter data")?;
        assert_eq!(waiter.status, ExperimentStatus::Queued);
        assert_eq!(waiter.queue_position, Some(1));
        assert_eq!(executor.invocation_count(), 0);

        let rec_env = worker
            .control_experiment(
                RequestId::new("req_recover_orphans")?,
                ExpControlInput {
                    action: ControlAction::RecoverOrphans,
                    exp_id: None,
                    reason: Some("reclaim_crashed_gpu_holder".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(rec_env.status, EnvelopeStatus::Ok);
        let rec_data = rec_env.data.ok_or("missing recover data")?;
        assert_eq!(rec_data.recovered_exp_ids, vec![stale_id.clone()]);

        let finished =
            wait_for_terminal_record(&store, &waiter.exp_id, Duration::from_secs(5)).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);
        let _ = worker.wait_for_experiment(&waiter.exp_id).await?;

        let obs = executor.observed();
        assert_eq!(obs.len(), 1);
        assert_eq!(obs[0].exp_id, waiter.exp_id);
        assert_eq!(obs[0].cuda_visible.as_deref(), Some("0"));
        assert_eq!(count_lock_files(ws.path())?, 0);

        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn dual_gpu_pin_and_error_release_with_bounded_wait_promotion() -> Result<(), Box<dyn Error>> {
    let rt = build_rt()?;
    let ws = TempWorkspace::new("dual_gpu_pin_err")?;
    let store = Arc::new(TestMemoryStore::new());
    let executor = Arc::new(GatedRecordingExecutor::new());
    executor.hold_tag("gpu1_fail");
    executor.fail_tag_with_error("gpu1_fail", "synthetic_exec_boom");
    let clock = Arc::new(FakeClock::new(1_700_000_080_000));
    let probe = Arc::new(MockGpuProbe::dual_gpu());
    let worker = Arc::new(make_worker(
        ws.path(),
        Arc::clone(&store),
        Arc::clone(&executor),
        Arc::clone(&clock),
        probe,
    )?);

    rt.block_on(async {
        let pin1 = worker
            .submit_experiment(
                RequestId::new("req_pin_1")?,
                gpu_submit_input(
                    "gpu1_fail",
                    "gpu1_fail",
                    Some(GpuPolicy::Pin { index: 1 }),
                    BTreeMap::new(),
                    None,
                ),
            )
            .await
            .data
            .ok_or("missing pin1 data")?;
        assert_eq!(pin1.status, ExperimentStatus::Running);
        assert_eq!(pin1.gpu_lease.as_ref().map(|l| l.gpu_index), Some(1));
        executor.wait_until_started_count(1).await?;

        let worker_bg = Arc::clone(&worker);
        let waiter_req_id = RequestId::new("req_pin_1_waiter")?;
        let waiter_handle = tokio::spawn(async move {
            worker_bg
                .submit_experiment(
                    waiter_req_id,
                    gpu_submit_input(
                        "gpu1_waiter",
                        "gpu1_waiter",
                        Some(GpuPolicy::Pin { index: 1 }),
                        BTreeMap::new(),
                        Some(5),
                    ),
                )
                .await
        });

        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        let ws_id = WorkspaceId::new("gpu_ws")?;
        while store.list_queued_experiments(&ws_id, 10)?.is_empty()
            && tokio::time::Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(store.list_queued_experiments(&ws_id, 10)?.len(), 1);

        executor.release_tag("gpu1_fail");
        let failed_rec = worker.wait_for_experiment(&pin1.exp_id).await?;
        assert_eq!(failed_rec.status, ExperimentStatus::Failed);

        let waiter_env = waiter_handle.await?;
        assert_eq!(
            waiter_env.status,
            EnvelopeStatus::Ok,
            "waiter failed: {:?}",
            waiter_env.error
        );
        let waiter_data = waiter_env.data.ok_or("missing waiter data")?;
        assert_eq!(waiter_data.status, ExperimentStatus::Succeeded);
        assert_eq!(waiter_data.gpu_lease.as_ref().map(|l| l.gpu_index), Some(1));
        let _ = worker.wait_for_experiment(&waiter_data.exp_id).await?;

        let obs = executor.observed();
        assert_eq!(obs.len(), 2);
        assert_eq!(obs[0].cuda_visible.as_deref(), Some("1"));
        assert_eq!(obs[1].cuda_visible.as_deref(), Some("1"));
        assert_eq!(count_lock_files(ws.path())?, 0);

        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn r5_combined_early_stop_guard_and_gpu_queue_auto_promotion() -> Result<(), Box<dyn Error>> {
    let rt = build_rt()?;
    let python = find_python_binary().ok_or("python binary required for combined R5 test")?;
    let ws = TempWorkspace::new("r5_guard_gpu_queue")?;

    let go_flag = ws.path().join("go_run1.flag");
    let script_run1 = ws.path().join("train_r5_run1.py");
    std::fs::write(
        &script_run1,
        concat!(
            "import os, time\n",
            "print('cuda=' + os.environ.get('CUDA_VISIBLE_DEVICES', 'missing'), flush=True)\n",
            "deadline = time.time() + 5.0\n",
            "while not os.path.exists('go_run1.flag') and time.time() < deadline:\n",
            "    time.sleep(0.02)\n",
            "print('step=1 total_loss=0.90', flush=True)\n",
            "print('step=2 total_loss=0.20', flush=True)\n",
            "time.sleep(30)\n",
        ),
    )?;
    let script_run2 = ws.path().join("train_r5_run2.py");
    std::fs::write(
        &script_run2,
        concat!(
            "import os, time\n",
            "print('cuda=' + os.environ.get('CUDA_VISIBLE_DEVICES', 'missing'), flush=True)\n",
            "print('step=1 total_loss=0.90', flush=True)\n",
            "print('step=2 total_loss=0.20', flush=True)\n",
            "time.sleep(30)\n",
        ),
    )?;

    let store = Arc::new(TestMemoryStore::new());
    let executor = Arc::new(RecordingSubprocessExecutor::new());
    let probe = Arc::new(MockGpuProbe::single_rtx_2080_ti());
    let ws_cfg = WorkspaceConfig::default_for_workspace(WorkspaceId::new("gpu_ws")?);
    let worker_cfg = WorkerConfig::from_workspace(ws.path().to_path_buf(), ws_cfg);
    let worker = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn CommandExecutor>]),
        Arc::new(SimpleLogProcessor),
        Arc::new(NoopPaperAuditor),
        Arc::new(SystemClock),
        worker_cfg,
    )?
    .with_gpu_probe(probe);

    let guard = EarlyStopGuard {
        target_metric: "total_loss".to_owned(),
        goal: GuardGoal::Min,
        threshold: 0.25,
        patience_steps: DEFAULT_GUARD_PATIENCE_STEPS,
        plateau_epsilon: DEFAULT_GUARD_PLATEAU_EPSILON,
        nan_patience: DEFAULT_GUARD_NAN_PATIENCE,
        min_warmup_steps: None,
    };

    rt.block_on(async {
        let invalid_combo = worker
            .submit_experiment(
                RequestId::new("req_r5_invalid_combo")?,
                ExpSubmitInput {
                    name: "r5_invalid_combo".to_owned(),
                    command: vec![python.clone(), "train_r5_run1.py".to_owned()],
                    cwd_rel: Some(".".to_owned()),
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: None,
                    capture_artifacts: None,
                    guard: Some(EarlyStopGuard {
                        target_metric: "   ".to_owned(),
                        ..guard.clone()
                    }),
                    gpu_policy: Some(GpuPolicy::Auto),
                },
            )
            .await;
        assert_eq!(invalid_combo.status, EnvelopeStatus::Error);
        assert_eq!(
            invalid_combo.error.map(|e| e.code),
            Some(ErrorCode::InvalidInput)
        );
        assert!(
            store
                .list_experiments(&WorkspaceId::new("gpu_ws")?, 10)?
                .is_empty()
        );
        assert_eq!(count_lock_files(ws.path())?, 0);

        let sub1 = worker
            .submit_experiment(
                RequestId::new("req_r5_guard_run1")?,
                ExpSubmitInput {
                    name: "r5_guard_seed_1".to_owned(),
                    command: vec![python.clone(), "train_r5_run1.py".to_owned()],
                    cwd_rel: Some(".".to_owned()),
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: None,
                    capture_artifacts: None,
                    guard: Some(guard.clone()),
                    gpu_policy: Some(GpuPolicy::Auto),
                },
            )
            .await;
        assert_eq!(sub1.status, EnvelopeStatus::Ok);
        let d1 = sub1.data.ok_or("missing run1 data")?;
        assert_eq!(d1.status, ExperimentStatus::Running);
        assert_eq!(d1.gpu_lease.as_ref().map(|l| l.gpu_index), Some(0));

        let sub2 = worker
            .submit_experiment(
                RequestId::new("req_r5_guard_run2")?,
                ExpSubmitInput {
                    name: "r5_guard_seed_2".to_owned(),
                    command: vec![python, "train_r5_run2.py".to_owned()],
                    cwd_rel: Some(".".to_owned()),
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: None,
                    capture_artifacts: None,
                    guard: Some(guard.clone()),
                    gpu_policy: Some(GpuPolicy::Auto),
                },
            )
            .await;
        assert_eq!(sub2.status, EnvelopeStatus::Ok);
        let d2 = sub2.data.ok_or("missing run2 data")?;
        assert_eq!(d2.status, ExperimentStatus::Queued);
        assert_eq!(d2.queue_position, Some(1));
        assert!(d2.gpu_lease.is_none());
        assert_eq!(store.get_experiment_guard(&d2.exp_id)?, Some(guard));
        assert_eq!(
            store.get_experiment_gpu_policy(&d2.exp_id)?,
            Some(GpuPolicy::Auto)
        );

        let t1 = Instant::now();
        std::fs::write(&go_flag, b"go\n")?;
        let r1 = worker.wait_for_experiment(&d1.exp_id).await?;
        let run1_elapsed = t1.elapsed();
        assert!(
            run1_elapsed < Duration::from_secs(5),
            "Run 1 early stop exceeded 5s: {run1_elapsed:?}"
        );
        assert_eq!(r1.status, ExperimentStatus::Succeeded);
        assert_eq!(r1.exit_code, Some(0));
        let events1 = store.list_experiment_events(&d1.exp_id)?;
        assert!(
            events1
                .iter()
                .any(|ev| ev.to_status == ExperimentStatus::Succeeded
                    && ev.reason == "guard.target_reached")
        );

        let t2 = Instant::now();
        let r2 = wait_for_terminal_record(&store, &d2.exp_id, Duration::from_secs(5)).await?;
        let _ = worker.wait_for_experiment(&d2.exp_id).await?;
        let run2_elapsed = t2.elapsed();
        assert!(
            run2_elapsed < Duration::from_secs(5),
            "Run 2 promoted early stop exceeded 5s: {run2_elapsed:?}"
        );
        assert_eq!(r2.status, ExperimentStatus::Succeeded);
        assert_eq!(r2.exit_code, Some(0));
        let events2 = store.list_experiment_events(&d2.exp_id)?;
        assert!(
            events2
                .iter()
                .any(|ev| ev.to_status == ExperimentStatus::Succeeded
                    && ev.reason == "guard.target_reached")
        );

        for (label, exp_id) in [("run1", &d1.exp_id), ("run2", &d2.exp_id)] {
            let status_env = worker
                .control_experiment(
                    RequestId::new(format!("req_r5_status_{label}"))?,
                    ExpControlInput {
                        action: ControlAction::Status,
                        exp_id: Some(exp_id.clone()),
                        reason: None,
                        wait_secs: None,
                    },
                )
                .await;
            assert_eq!(status_env.status, EnvelopeStatus::Ok);
            let status_data = status_env.data.ok_or("missing status data")?;
            assert_eq!(
                status_data.current_status,
                Some(ExperimentStatus::Succeeded)
            );
            let verdict = status_data
                .guard_verdict
                .ok_or_else(|| format!("missing guard_verdict for {label}"))?;
            assert_eq!(verdict.trigger, GuardTrigger::TargetReached);
            assert_eq!(verdict.step, Some(2));
            let obs_val = verdict.observed_value.ok_or("missing observed_value")?;
            assert!((obs_val - 0.20).abs() <= 1e-6);
        }

        let obs = executor.observed();
        assert_eq!(obs.len(), 2);
        assert_eq!(obs[0].exp_id, d1.exp_id);
        assert_eq!(obs[0].cuda_visible.as_deref(), Some("0"));
        assert_eq!(obs[0].hip_visible.as_deref(), Some("0"));
        assert_eq!(obs[0].rocr_visible.as_deref(), Some("0"));
        assert_eq!(obs[1].exp_id, d2.exp_id);
        assert_eq!(obs[1].cuda_visible.as_deref(), Some("0"));
        assert_eq!(obs[1].hip_visible.as_deref(), Some("0"));
        assert_eq!(obs[1].rocr_visible.as_deref(), Some("0"));
        assert_eq!(executor.max_concurrent(), 1);
        assert_eq!(count_lock_files(ws.path())?, 0);

        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn r5_guard_non_finite_releases_gpu_lease_and_promotes_waiter() -> Result<(), Box<dyn Error>> {
    let rt = build_rt()?;
    let python = find_python_binary().ok_or("python binary required for guard non_finite test")?;
    let ws = TempWorkspace::new("r5_guard_nan_gpu_queue")?;

    let go_flag = ws.path().join("go_nan.flag");
    std::fs::write(
        ws.path().join("train_nan.py"),
        concat!(
            "import os, time\n",
            "deadline = time.time() + 5.0\n",
            "while not os.path.exists('go_nan.flag') and time.time() < deadline:\n",
            "    time.sleep(0.02)\n",
            "print('step=1 total_loss=nan', flush=True)\n",
            "print('step=2 total_loss=nan', flush=True)\n",
            "time.sleep(30)\n",
        ),
    )?;
    std::fs::write(
        ws.path().join("train_ok.py"),
        concat!(
            "import time\n",
            "print('step=1 total_loss=0.10', flush=True)\n",
            "time.sleep(30)\n",
        ),
    )?;

    let store = Arc::new(TestMemoryStore::new());
    let executor = Arc::new(RecordingSubprocessExecutor::new());
    let probe = Arc::new(MockGpuProbe::single_rtx_2080_ti());
    let ws_cfg = WorkspaceConfig::default_for_workspace(WorkspaceId::new("gpu_ws")?);
    let worker_cfg = WorkerConfig::from_workspace(ws.path().to_path_buf(), ws_cfg);
    let worker = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn CommandExecutor>]),
        Arc::new(SimpleLogProcessor),
        Arc::new(NoopPaperAuditor),
        Arc::new(SystemClock),
        worker_cfg,
    )?
    .with_gpu_probe(probe);

    let guard = EarlyStopGuard {
        target_metric: "total_loss".to_owned(),
        goal: GuardGoal::Min,
        threshold: 0.25,
        patience_steps: DEFAULT_GUARD_PATIENCE_STEPS,
        plateau_epsilon: DEFAULT_GUARD_PLATEAU_EPSILON,
        nan_patience: 2,
        min_warmup_steps: None,
    };

    rt.block_on(async {
        let d1 = worker
            .submit_experiment(
                RequestId::new("req_nan_gpu_1")?,
                ExpSubmitInput {
                    name: "nan_gpu_1".to_owned(),
                    command: vec![python.clone(), "train_nan.py".to_owned()],
                    cwd_rel: Some(".".to_owned()),
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: None,
                    capture_artifacts: None,
                    guard: Some(guard.clone()),
                    gpu_policy: Some(GpuPolicy::Auto),
                },
            )
            .await
            .data
            .ok_or("missing nan run1 data")?;
        assert_eq!(d1.status, ExperimentStatus::Running);

        let d2 = worker
            .submit_experiment(
                RequestId::new("req_nan_gpu_2")?,
                ExpSubmitInput {
                    name: "ok_gpu_2".to_owned(),
                    command: vec![python, "train_ok.py".to_owned()],
                    cwd_rel: Some(".".to_owned()),
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: None,
                    capture_artifacts: None,
                    guard: Some(guard),
                    gpu_policy: Some(GpuPolicy::Auto),
                },
            )
            .await
            .data
            .ok_or("missing ok run2 data")?;
        assert_eq!(d2.status, ExperimentStatus::Queued);
        assert_eq!(d2.queue_position, Some(1));

        std::fs::write(&go_flag, b"go\n")?;
        let r1 = worker.wait_for_experiment(&d1.exp_id).await?;
        assert_eq!(r1.status, ExperimentStatus::Cancelled);
        let events1 = store.list_experiment_events(&d1.exp_id)?;
        assert!(events1.iter().any(
            |ev| ev.to_status == ExperimentStatus::Cancelled && ev.reason == "guard.non_finite"
        ));

        let r2 = wait_for_terminal_record(&store, &d2.exp_id, Duration::from_secs(5)).await?;
        let _ = worker.wait_for_experiment(&d2.exp_id).await?;
        assert_eq!(r2.status, ExperimentStatus::Succeeded);
        let events2 = store.list_experiment_events(&d2.exp_id)?;
        assert!(
            events2
                .iter()
                .any(|ev| ev.to_status == ExperimentStatus::Succeeded
                    && ev.reason == "guard.target_reached")
        );
        assert_eq!(executor.max_concurrent(), 1);
        assert_eq!(count_lock_files(ws.path())?, 0);

        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}
