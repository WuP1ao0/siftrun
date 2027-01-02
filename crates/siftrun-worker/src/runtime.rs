use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use siftrun_core::{
    ArtifactDelta, ArtifactEntry, ArtifactRef, AuditMode, AuditRequest, AuditSeverity,
    AuditSummary, AuditVerdict, AuditorStatus, BoundedJson, CancelToken, CaptureArtifactsSpec,
    Clock, CommandExecutor, CompressionStats, ControlAction, CoreError, DEFAULT_LOG_LIMIT,
    DEFAULT_RECENT_LIMIT, EarlyStopGuard, ExecRequest, ExecTargetKind, ExecTargetSpec,
    ExecTermination, ExpControlData, ExpControlInput, ExpSubmitData, ExpSubmitInput, ExperimentId,
    ExperimentRecord, ExperimentStatus, ExperimentStore, ExternalRunReader, ExtractedMetric,
    GpuInventory, GpuLeaseView, GpuPolicy, GpuProbe, GuardTrigger, GuardVerdict, LogAndMetricsData,
    LogAndMetricsInput, LogChunkRecord, LogLineView, LogProcessor, LogQueryMode, LogStream,
    LogStreamSink, MAX_ENVELOPE_BYTES, MAX_ID_LEN, MAX_LOG_LIMIT, MAX_REASON_LEN, MAX_RECENT_LIMIT,
    MetricPointView, MetricQuery, NewExperiment, NewLogChunk, PaperAuditor, QueueSnapshot,
    RequestId, ResponseEnvelope, RuntimeEnvSnapshot, SAFE_RPC_WAIT_SECS, StatusTransition,
    TruncationMeta, WorkspaceRecord, WorkspaceStatusData, WorkspaceStatusInput, encode_seq_cursor,
    truncate_utf8_bytes, validate_env_map, validate_experiment_name, validate_relative_path,
    validate_timeout_secs, validate_wait_secs,
};
use tokio::io::AsyncReadExt;
use tokio::sync::Notify;

use crate::brief::build_repro_brief;
use crate::compare::{CompareExecutionContext, build_compare_data, maybe_persist_compare_overflow};
use crate::config::WorkerConfig;
use crate::dedup::CrossChunkMetricDedup;
use crate::framing::StreamCoalescer;
use crate::gpu_lease::{GpuLeaseAcquisition, GpuLeaseManager, inject_gpu_env};
use crate::gpu_queue::{
    GpuLeaseHistoryCache, GpuLeaseHold, GpuLiveCache, NoopGpuProbe, QUEUE_WAIT_POLL_MS,
    QUEUED_GPU_NEXT_HINT, acquire_lease_blocking, build_queued_run_views,
    cancel_queued_rejected_experiment, check_policy_impossible_for_inventory,
    format_degraded_gpu_hint, is_experiment_terminal_or_missing, list_active_leases_blocking,
    list_queued_records_lossy, load_optional_gpu_policy, persist_experiment_gpu_policy,
    probe_gpu_fresh, release_lease_blocking, validate_gpu_env_conflicts,
};
use crate::guard_driver::{
    GuardVerdictCache, StreamingGuardEvaluator, guard_trigger_reason, is_unsupported_store_error,
    reconstruct_guard_verdict_from_store,
};
use crate::snapshot::{self, MAX_PERSISTED_ARTIFACTS, SnapshotPhase, WorkspaceSnapshot};
use crate::summary::{
    SUMMARY_CHUNK_SCAN_MIN_LIMIT, SUMMARY_ENVELOPE_FRAME_RESERVE_BYTES, SUMMARY_METRIC_SCAN_LIMIT,
    SummaryAssemblyInput, assemble_summary, chunks_to_matching_line_views, merge_summary_chunks,
};

const TOOL_WORKSPACE_STATUS: &str = "workspace_status";
const TOOL_EXP_SUBMIT: &str = "exp_submit";
const TOOL_EXP_CONTROL: &str = "exp_control";
const TOOL_LOG_AND_METRICS: &str = "log_and_metrics";
const DEFAULT_SUBMIT_NEXT_HINT: &str =
    "poll via exp_control(action=status) or inspect via log_and_metrics";
const STILL_RUNNING_NEXT_HINT: &str = "still running; wait via exp_control(action=status, wait_secs=...) or inspect via log_and_metrics";
const TERMINAL_NEXT_HINT: &str =
    "completed; inline summary included (or query log_and_metrics for full logs/metrics)";
const INLINE_SUMMARY_LIMIT: u32 = 12;
const MAX_INLINE_COBUDGET_AUDIT_BYTES: usize = 1_200;
const INLINE_SUMMARY_EXTRA_MARGIN_BYTES: usize = 96;
const AUDIT_TIMEOUT_REASON: &str = "audit_timeout";
const CANCEL_WAIT_TIMEOUT_MS: u64 = 1_500;
const MAX_LINE_VIEW_BYTES: usize = 1_024;
const MAX_ID_ALLOCATION_ATTEMPTS: u64 = 10_000;
const RAW_ARTIFACT_BUF_BYTES: usize = 65_536;
const MIN_FLUSH_TICKER_INTERVAL_MS: u64 = 25;
const MAX_FLUSH_TICKER_INTERVAL_MS: u64 = 250;
const FATAL_RECOVERY_PAGE_SIZE: u32 = 200;
const MAX_FATAL_RECOVERY_CHUNKS: usize = 2_000;
const MAX_RECOVERED_FATAL_CHUNKS: usize = 16;
const INVALID_CURSOR_MSG: &str =
    "invalid cursor format; expected 'seq:<u64>' or 'seq:<u64>:<chunk_id>'";
const MAX_FINGERPRINT_FILES: usize = 2_000;
const MAX_FINGERPRINT_DEPTH: usize = 6;
pub(crate) const MAX_CACHED_ARTIFACT_DELTAS: usize = 64;
const RUNTIME_ENV_PROBE_TIMEOUT_SECS: u64 = 5;
const MAX_RUNTIME_ENV_PROBE_STDOUT_BYTES: usize = 8_192;
const MAX_RUNTIME_ENV_FIELD_BYTES: usize = 128;
const PYTHON_RUNTIME_ENV_PROBE_SCRIPT: &str = concat!(
    "import json,sys,importlib.util\n",
    "d={\"python_version\":sys.version.split()[0],\"torch_version\":None,\"cuda_available\":None,\"gpu_name\":None,\"gpu_vram_mb\":None,\"bf16_supported\":None,\"triton_available\":None,\"probe_error\":None}\n",
    "try:\n",
    " import torch\n",
    " d[\"torch_version\"]=getattr(torch,\"__version__\",None)\n",
    " c=bool(torch.cuda.is_available())\n",
    " d[\"cuda_available\"]=c\n",
    " if c:\n",
    "  d[\"gpu_name\"]=torch.cuda.get_device_name(0)\n",
    "  d[\"gpu_vram_mb\"]=int(torch.cuda.get_device_properties(0).total_memory//(1024*1024))\n",
    " try:\n",
    "  d[\"bf16_supported\"]=bool(torch.cuda.is_bf16_supported())\n",
    " except Exception:\n",
    "  pass\n",
    "except Exception as e:\n",
    " d[\"probe_error\"]=\"torch_unavailable:\"+str(e)[:80]\n",
    "try:\n",
    " d[\"triton_available\"]=importlib.util.find_spec(\"triton\") is not None\n",
    "except Exception:\n",
    " pass\n",
    "print(json.dumps(d))\n",
);
const FINGERPRINT_EXCLUDED_DIRS: &[&str] = &[
    ".git",
    ".siftrun",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "target",
    "exps",
    ".pytest_cache",
    ".mypy_cache",
];
const FINGERPRINT_EXACT_FILES: &[&str] = &[
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "environment.yml",
    "environment.yaml",
    "uv.lock",
    "Cargo.toml",
    "package.json",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParsedLogCursor {
    AfterSeq(u64),
    AfterSeqChunk { seq: u64, chunk_id: i64 },
}

pub(crate) fn parse_log_cursor(cursor: &str) -> Result<ParsedLogCursor, CoreError> {
    let rest = cursor
        .strip_prefix("seq:")
        .ok_or_else(|| CoreError::InvalidInput(INVALID_CURSOR_MSG.to_owned()))?;
    if let Some((seq_part, chunk_id_part)) = rest.split_once(':') {
        if seq_part.is_empty()
            || chunk_id_part.is_empty()
            || !seq_part.bytes().all(|b| b.is_ascii_digit())
            || !chunk_id_part.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(CoreError::InvalidInput(INVALID_CURSOR_MSG.to_owned()));
        }
        let seq = seq_part
            .parse::<u64>()
            .map_err(|_| CoreError::InvalidInput(INVALID_CURSOR_MSG.to_owned()))?;
        if i64::try_from(seq).is_err() {
            return Err(CoreError::InvalidInput(INVALID_CURSOR_MSG.to_owned()));
        }
        let chunk_id = chunk_id_part
            .parse::<i64>()
            .map_err(|_| CoreError::InvalidInput(INVALID_CURSOR_MSG.to_owned()))?;
        if chunk_id < 0 {
            return Err(CoreError::InvalidInput(INVALID_CURSOR_MSG.to_owned()));
        }
        Ok(ParsedLogCursor::AfterSeqChunk { seq, chunk_id })
    } else {
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            return Err(CoreError::InvalidInput(INVALID_CURSOR_MSG.to_owned()));
        }
        let seq = rest
            .parse::<u64>()
            .map_err(|_| CoreError::InvalidInput(INVALID_CURSOR_MSG.to_owned()))?;
        if i64::try_from(seq).is_err() {
            return Err(CoreError::InvalidInput(INVALID_CURSOR_MSG.to_owned()));
        }
        Ok(ParsedLogCursor::AfterSeq(seq))
    }
}

pub(crate) fn encode_chunk_cursor(seq: u64, chunk_id: i64, next_chunk_shares_seq: bool) -> String {
    if next_chunk_shares_seq {
        format!("seq:{seq}:{chunk_id}")
    } else {
        encode_seq_cursor(seq)
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[derive(Clone)]
struct ActiveTaskEntry {
    cancel_token: CancelToken,
    finished: Arc<AtomicBool>,
    done: Arc<Notify>,
}

struct ActiveTaskCleanup {
    exp_id: ExperimentId,
    active_tasks: Arc<Mutex<HashMap<ExperimentId, ActiveTaskEntry>>>,
    finished: Arc<AtomicBool>,
    done: Arc<Notify>,
}

impl Drop for ActiveTaskCleanup {
    fn drop(&mut self) {
        let mut guard = lock_unpoisoned(&self.active_tasks);
        guard.remove(&self.exp_id);
        drop(guard);
        self.finished.store(true, Ordering::Release);
        self.done.notify_waiters();
    }
}

struct AdmittingGuard {
    exp_id: ExperimentId,
    admitting: Arc<Mutex<HashSet<ExperimentId>>>,
    released: bool,
}

impl AdmittingGuard {
    fn new(admitting: Arc<Mutex<HashSet<ExperimentId>>>, exp_id: ExperimentId) -> Self {
        {
            let mut guard = lock_unpoisoned(&admitting);
            guard.insert(exp_id.clone());
        }
        Self {
            exp_id,
            admitting,
            released: false,
        }
    }

    fn release(mut self) {
        self.release_inner();
    }

    fn release_inner(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let mut guard = lock_unpoisoned(&self.admitting);
        guard.remove(&self.exp_id);
    }
}

impl Drop for AdmittingGuard {
    fn drop(&mut self) {
        self.release_inner();
    }
}

struct FlushTickerGuard {
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl FlushTickerGuard {
    fn spawn(sink: Arc<StreamingLogSink>, flush_interval_ms: u64) -> Self {
        let poll_ms = (flush_interval_ms / 4)
            .clamp(MIN_FLUSH_TICKER_INTERVAL_MS, MAX_FLUSH_TICKER_INTERVAL_MS);
        let period = Duration::from_millis(poll_ms);
        let handle = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(period);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                sink.flush_due();
            }
        });
        Self {
            handle: Some(handle),
        }
    }

    async fn stop(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
            let _ = handle.await;
        }
    }
}

impl Drop for FlushTickerGuard {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

struct PendingArtifactCapture {
    spec: CaptureArtifactsSpec,
    pre: WorkspaceSnapshot,
}

pub(crate) struct ArtifactDeltaCache {
    map: HashMap<ExperimentId, ArtifactDelta>,
    order: VecDeque<ExperimentId>,
}

impl ArtifactDeltaCache {
    pub(crate) fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub(crate) fn insert(&mut self, exp_id: ExperimentId, delta: ArtifactDelta) {
        if let Some(existing) = self.map.get_mut(&exp_id) {
            *existing = delta;
            return;
        }
        while self.len() >= MAX_CACHED_ARTIFACT_DELTAS {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.map.remove(&oldest);
        }
        self.order.push_back(exp_id.clone());
        self.map.insert(exp_id, delta);
    }

    pub(crate) fn get(&self, exp_id: &ExperimentId) -> Option<&ArtifactDelta> {
        self.map.get(exp_id)
    }

    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }
}

#[derive(Clone)]
struct PreExecAuditOutcome {
    summary: AuditSummary,
    degraded: bool,
    blocked_by_audit_fail: bool,
}

struct CachedWorkspaceAudit {
    audit_dir: PathBuf,
    fingerprint: u64,
    outcome: PreExecAuditOutcome,
}

struct AuditEvaluation {
    outcome: PreExecAuditOutcome,
    has_workspace_fingerprint: bool,
}

#[derive(Clone, Copy)]
struct StreamFramingConfig {
    flush_bytes: usize,
    flush_interval_ms: u64,
    max_raw_artifact_bytes: u64,
}

struct RawArtifactWriterState {
    writer: Option<BufWriter<std::fs::File>>,
    raw_written_bytes: u64,
    raw_truncated: bool,
}

impl RawArtifactWriterState {
    fn new() -> Self {
        Self {
            writer: None,
            raw_written_bytes: 0,
            raw_truncated: false,
        }
    }
}

struct StreamingLogSink {
    exp_id: ExperimentId,
    store: Arc<dyn ExperimentStore>,
    log_processor: Arc<dyn LogProcessor>,
    clock: Arc<dyn Clock>,
    artifact_ref: Option<ArtifactRef>,
    raw_log_path: Option<PathBuf>,
    max_raw_artifact_bytes: u64,
    raw_file: Mutex<RawArtifactWriterState>,
    stdout_coalescer: Mutex<StreamCoalescer>,
    stderr_coalescer: Mutex<StreamCoalescer>,
    metric_dedup: Mutex<CrossChunkMetricDedup>,
    cancel_token: CancelToken,
    guard_evaluator: Option<Mutex<StreamingGuardEvaluator>>,
    seq: AtomicU64,
    had_output: AtomicBool,
}

struct StreamingLogSinkInit {
    exp_id: ExperimentId,
    store: Arc<dyn ExperimentStore>,
    log_processor: Arc<dyn LogProcessor>,
    clock: Arc<dyn Clock>,
    artifact_ref: Option<ArtifactRef>,
    raw_log_path: Option<PathBuf>,
    framing: StreamFramingConfig,
    cancel_token: CancelToken,
    guard: Option<EarlyStopGuard>,
}

impl StreamingLogSink {
    fn new(init: StreamingLogSinkInit) -> Self {
        Self {
            exp_id: init.exp_id,
            store: init.store,
            log_processor: init.log_processor,
            clock: init.clock,
            artifact_ref: init.artifact_ref,
            raw_log_path: init.raw_log_path,
            max_raw_artifact_bytes: init.framing.max_raw_artifact_bytes,
            raw_file: Mutex::new(RawArtifactWriterState::new()),
            stdout_coalescer: Mutex::new(StreamCoalescer::new(
                init.framing.flush_bytes,
                init.framing.flush_interval_ms,
            )),
            stderr_coalescer: Mutex::new(StreamCoalescer::new(
                init.framing.flush_bytes,
                init.framing.flush_interval_ms,
            )),
            metric_dedup: Mutex::new(CrossChunkMetricDedup::new()),
            cancel_token: init.cancel_token,
            guard_evaluator: init
                .guard
                .map(|g| Mutex::new(StreamingGuardEvaluator::new(g))),
            seq: AtomicU64::new(1),
            had_output: AtomicBool::new(false),
        }
    }

    pub(crate) fn had_output(&self) -> bool {
        self.had_output.load(Ordering::Acquire)
    }

    fn guard_verdict(&self) -> Option<GuardVerdict> {
        let evaluator = self.guard_evaluator.as_ref()?;
        let guard = lock_unpoisoned(evaluator);
        guard.verdict()
    }

    fn evaluate_guard_metrics(&self, metrics: &[ExtractedMetric]) {
        if metrics.is_empty() || self.cancel_token.is_cancelled() {
            return;
        }
        let Some(evaluator) = self.guard_evaluator.as_ref() else {
            return;
        };
        let triggered = {
            let mut guard = lock_unpoisoned(evaluator);
            guard.evaluate_chunk_metrics(metrics).is_some()
        };
        if triggered {
            self.cancel_token.cancel();
        }
    }

    fn append_raw_artifact(&self, bytes: &[u8]) {
        let Some(path) = self.raw_log_path.as_ref() else {
            return;
        };
        let mut state = lock_unpoisoned(&self.raw_file);
        if state.raw_truncated {
            return;
        }
        if state.writer.is_none() {
            if let Some(parent) = path.parent()
                && std::fs::create_dir_all(parent).is_err()
            {
                return;
            }
            match OpenOptions::new().create(true).append(true).open(path) {
                Ok(file) => {
                    state.writer = Some(BufWriter::with_capacity(RAW_ARTIFACT_BUF_BYTES, file));
                }
                Err(_) => return,
            }
        }
        let remaining = self
            .max_raw_artifact_bytes
            .saturating_sub(state.raw_written_bytes);
        let chunk_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if chunk_len <= remaining {
            if let Some(writer) = state.writer.as_mut() {
                let _ = writer.write_all(bytes);
            }
            state.raw_written_bytes = state.raw_written_bytes.saturating_add(chunk_len);
        } else {
            if let Some(writer) = state.writer.as_mut() {
                let prefix_len = usize::try_from(remaining)
                    .unwrap_or(bytes.len())
                    .min(bytes.len());
                if prefix_len > 0 {
                    let _ = writer.write_all(&bytes[..prefix_len]);
                }
                let notice = format!(
                    "\n[siftrun] raw artifact truncated at {} bytes\n",
                    self.max_raw_artifact_bytes
                );
                let _ = writer.write_all(notice.as_bytes());
                let _ = writer.flush();
            }
            state.raw_written_bytes = self.max_raw_artifact_bytes;
            state.raw_truncated = true;
        }
    }

    fn emit_frame(&self, stream: LogStream, bytes: &[u8], now_ms: i64) {
        if bytes.is_empty() {
            return;
        }
        let processed = self.log_processor.process_chunk(stream, bytes);
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let guard_metrics =
            if self.guard_evaluator.is_some() && !processed.extracted_metrics.is_empty() {
                processed.extracted_metrics.clone()
            } else {
                Vec::new()
            };
        let filtered_metrics = if processed.extracted_metrics.is_empty() {
            Vec::new()
        } else {
            let mut guard = lock_unpoisoned(&self.metric_dedup);
            guard.filter_batch(processed.extracted_metrics)
        };
        let new_chunk = NewLogChunk {
            exp_id: self.exp_id.clone(),
            stream: processed.stream,
            seq,
            raw_bytes: processed.raw_bytes,
            compacted_bytes: processed.compacted_bytes,
            raw_line_count: processed.raw_line_count,
            compacted_line_count: processed.compacted_line_count,
            has_fatal_trace: processed.has_fatal_trace,
            content_text: processed.compacted_text,
            artifact_ref: self.artifact_ref.clone(),
            created_at_ms: now_ms,
        };
        let _ = self.store.append_log_chunk(&new_chunk);
        if !filtered_metrics.is_empty() {
            let _ = self
                .store
                .record_metrics(&self.exp_id, seq, now_ms, &filtered_metrics);
        }
        self.evaluate_guard_metrics(&guard_metrics);
    }

    fn coalescer_for(&self, stream: LogStream) -> &Mutex<StreamCoalescer> {
        match stream {
            LogStream::Stdout => &self.stdout_coalescer,
            LogStream::Stderr => &self.stderr_coalescer,
        }
    }

    fn flush_due(&self) {
        let now_ms = self.clock.now_epoch_ms();
        let mut emitted_any = false;
        for stream in [LogStream::Stdout, LogStream::Stderr] {
            let mut guard = lock_unpoisoned(self.coalescer_for(stream));
            if let Some(frame) = guard.flush_if_due(now_ms) {
                self.emit_frame(stream, &frame, now_ms);
                emitted_any = true;
            }
        }
        if emitted_any {
            let mut raw_guard = lock_unpoisoned(&self.raw_file);
            if let Some(writer) = raw_guard.writer.as_mut() {
                let _ = writer.flush();
            }
        }
    }

    fn emit_diagnostic_stderr(&self, message: &str) {
        if message.is_empty() {
            return;
        }
        let needs_leading_newline = {
            let guard = lock_unpoisoned(&self.stderr_coalescer);
            guard.pending_needs_newline()
        };
        let needs_trailing_newline = !message.ends_with('\n');
        if !needs_leading_newline && !needs_trailing_newline {
            self.on_chunk(LogStream::Stderr, message.as_bytes());
            return;
        }
        let extra = usize::from(needs_leading_newline) + usize::from(needs_trailing_newline);
        let mut line = String::with_capacity(message.len().saturating_add(extra));
        if needs_leading_newline {
            line.push('\n');
        }
        line.push_str(message);
        if needs_trailing_newline {
            line.push('\n');
        }
        self.on_chunk(LogStream::Stderr, line.as_bytes());
    }

    fn finish(&self) {
        let now_ms = self.clock.now_epoch_ms();
        for stream in [LogStream::Stdout, LogStream::Stderr] {
            let mut guard = lock_unpoisoned(self.coalescer_for(stream));
            if let Some(frame) = guard.finish() {
                self.emit_frame(stream, &frame, now_ms);
            }
        }
        let mut raw_guard = lock_unpoisoned(&self.raw_file);
        if let Some(writer) = raw_guard.writer.as_mut() {
            let _ = writer.flush();
        }
    }
}

impl LogStreamSink for StreamingLogSink {
    fn on_chunk(&self, stream: LogStream, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.had_output.store(true, Ordering::Release);
        self.append_raw_artifact(bytes);
        let now_ms = self.clock.now_epoch_ms();
        let mut guard = lock_unpoisoned(self.coalescer_for(stream));
        let frames = guard.push(bytes, now_ms);
        for frame in frames {
            self.emit_frame(stream, &frame, now_ms);
        }
    }

    fn on_pid(&self, pid: u32) {
        let _ = self
            .store
            .set_experiment_pid(&self.exp_id, pid, self.clock.now_epoch_ms());
    }
}

pub fn executors_from_iter<I>(executors: I) -> HashMap<ExecTargetKind, Arc<dyn CommandExecutor>>
where
    I: IntoIterator<Item = Arc<dyn CommandExecutor>>,
{
    let mut map = HashMap::new();
    for executor in executors {
        map.insert(executor.target_kind(), executor);
    }
    map
}

enum LocalGpuAdmission {
    Started {
        status: ExperimentStatus,
        lease: Option<GpuLeaseView>,
        degraded_gpu_reason: Option<String>,
    },
    Queued {
        queue_position: Option<u32>,
    },
}

struct SpawnTaskParams {
    record: ExperimentRecord,
    executor: Arc<dyn CommandExecutor>,
    spawn_env: BTreeMap<String, String>,
    already_running: bool,
    gpu_lease: Option<GpuLeaseView>,
    pending_capture_spec: Option<Option<CaptureArtifactsSpec>>,
    guard: Option<EarlyStopGuard>,
}

#[derive(Clone)]
struct QueueExecutionCore {
    store: Arc<dyn ExperimentStore>,
    executors: Arc<HashMap<ExecTargetKind, Arc<dyn CommandExecutor>>>,
    log_processor: Arc<dyn LogProcessor>,
    clock: Arc<dyn Clock>,
    config: Arc<WorkerConfig>,
    active_tasks: Arc<Mutex<HashMap<ExperimentId, ActiveTaskEntry>>>,
    admitting_experiments: Arc<Mutex<HashSet<ExperimentId>>>,
    artifact_captures: Arc<Mutex<HashMap<ExperimentId, PendingArtifactCapture>>>,
    artifact_deltas: Arc<Mutex<ArtifactDeltaCache>>,
    guard_verdicts: Arc<Mutex<GuardVerdictCache>>,
    gpu_probe: Arc<dyn GpuProbe>,
    gpu_lease_manager: Arc<GpuLeaseManager>,
    queue_promote_lock: Arc<tokio::sync::Mutex<()>>,
    active_leases: Arc<Mutex<HashMap<ExperimentId, GpuLeaseView>>>,
    lease_history: Arc<Mutex<GpuLeaseHistoryCache>>,
    queued_capture_specs: Arc<Mutex<HashMap<ExperimentId, CaptureArtifactsSpec>>>,
    queue_notify: Arc<Notify>,
    shutting_down: Arc<AtomicBool>,
}

impl QueueExecutionCore {
    fn executor_for_target(
        &self,
        target: &ExecTargetSpec,
    ) -> Result<Arc<dyn CommandExecutor>, CoreError> {
        let kind = target.kind();
        self.executors.get(&kind).cloned().ok_or_else(|| {
            CoreError::InvalidInput(format!("no command executor registered for target: {kind}"))
        })
    }

    fn list_unspawned_queued_records(&self) -> Result<Vec<ExperimentRecord>, CoreError> {
        let queued = list_queued_records_lossy(&self.store, &self.config.workspace.workspace_id)?;
        let active_guard = lock_unpoisoned(&self.active_tasks);
        let admitting_guard = lock_unpoisoned(&self.admitting_experiments);
        Ok(queued
            .into_iter()
            .filter(|rec| {
                !active_guard.contains_key(&rec.exp_id) && !admitting_guard.contains(&rec.exp_id)
            })
            .collect())
    }

    fn queue_position_for(&self, exp_id: &ExperimentId) -> Result<Option<u32>, CoreError> {
        let queued = self.list_unspawned_queued_records()?;
        Ok(queued
            .iter()
            .position(|rec| rec.exp_id == *exp_id)
            .and_then(|idx| u32::try_from(idx.saturating_add(1)).ok()))
    }

    fn record_acquired_lease(&self, lease: &GpuLeaseView) {
        {
            let mut active = lock_unpoisoned(&self.active_leases);
            active.insert(lease.exp_id.clone(), lease.clone());
        }
        {
            let mut history = lock_unpoisoned(&self.lease_history);
            history.insert(lease.exp_id.clone(), lease.clone());
        }
    }

    fn recorded_lease_for(&self, exp_id: &ExperimentId) -> Option<GpuLeaseView> {
        {
            let active = lock_unpoisoned(&self.active_leases);
            if let Some(lease) = active.get(exp_id) {
                return Some(lease.clone());
            }
        }
        let history = lock_unpoisoned(&self.lease_history);
        history.get(exp_id).cloned()
    }

    async fn active_or_disk_lease_for(&self, exp_id: &ExperimentId) -> Option<GpuLeaseView> {
        {
            let active = lock_unpoisoned(&self.active_leases);
            if let Some(lease) = active.get(exp_id) {
                return Some(lease.clone());
            }
        }
        let leases = list_active_leases_blocking(
            &self.gpu_lease_manager,
            &self.store,
            self.clock.now_epoch_ms(),
        )
        .await
        .ok()?;
        leases.into_iter().find(|lease| lease.exp_id == *exp_id)
    }

    async fn promote_candidates_with_inventory(
        &self,
        candidates: &[ExperimentRecord],
        inventory: &GpuInventory,
    ) -> Vec<ExperimentId> {
        let mut promoted = Vec::new();
        for rec in candidates {
            if !matches!(rec.target, ExecTargetSpec::Local) {
                continue;
            }
            let already_active = {
                let guard = lock_unpoisoned(&self.active_tasks);
                guard.contains_key(&rec.exp_id)
            };
            let is_admitting = {
                let guard = lock_unpoisoned(&self.admitting_experiments);
                guard.contains(&rec.exp_id)
            };
            if already_active || is_admitting {
                continue;
            }
            let latest = match self.store.get_experiment(&rec.exp_id) {
                Ok(Some(latest)) => latest,
                Ok(None) | Err(_) => continue,
            };
            if latest.status != ExperimentStatus::Queued {
                continue;
            }
            let policy = load_optional_gpu_policy(&self.store, &latest.exp_id)
                .ok()
                .flatten()
                .unwrap_or(GpuPolicy::Auto);
            let guard = match load_optional_experiment_guard(&self.store, &latest.exp_id) {
                Ok(guard) => guard,
                Err(_) => continue,
            };
            let Ok(executor) = self.executor_for_target(&latest.target) else {
                continue;
            };
            let pending_spec = {
                let mut guard = lock_unpoisoned(&self.queued_capture_specs);
                guard.remove(&latest.exp_id)
            };

            if policy == GpuPolicy::None {
                let start_transition = StatusTransition {
                    exp_id: latest.exp_id.clone(),
                    expected_from: ExperimentStatus::Queued,
                    to_status: ExperimentStatus::Running,
                    reason: "execution_started".to_owned(),
                    exit_code: None,
                    os_pid: None,
                    now_ms: self.clock.now_epoch_ms(),
                };
                if let Ok(running) = self.store.transition_status(&start_transition) {
                    let spawn_env = running.env.clone();
                    self.spawn_experiment_task_inner(SpawnTaskParams {
                        record: running,
                        executor,
                        spawn_env,
                        already_running: true,
                        gpu_lease: None,
                        pending_capture_spec: Some(pending_spec),
                        guard,
                    });
                    promoted.push(latest.exp_id);
                }
                continue;
            }

            let acquisition = match acquire_lease_blocking(
                &self.gpu_lease_manager,
                &self.store,
                policy,
                inventory.clone(),
                latest.exp_id.clone(),
                std::process::id(),
                self.clock.now_epoch_ms(),
            )
            .await
            {
                Ok(outcome) => outcome,
                Err(_) => {
                    if let Some(spec) = pending_spec {
                        let mut guard = lock_unpoisoned(&self.queued_capture_specs);
                        guard.insert(latest.exp_id.clone(), spec);
                    }
                    continue;
                }
            };

            match acquisition {
                GpuLeaseAcquisition::Acquired(lease) => {
                    let mut spawn_env = latest.env.clone();
                    if inject_gpu_env(&mut spawn_env, &policy, Some(lease.gpu_index)).is_err() {
                        release_lease_blocking(
                            &self.gpu_lease_manager,
                            lease.exp_id.clone(),
                            lease.gpu_uuid.clone(),
                        )
                        .await;
                        let _ = self.store.transition_status(&StatusTransition {
                            exp_id: latest.exp_id.clone(),
                            expected_from: ExperimentStatus::Queued,
                            to_status: ExperimentStatus::Failed,
                            reason: "gpu.env_conflict".to_owned(),
                            exit_code: None,
                            os_pid: None,
                            now_ms: self.clock.now_epoch_ms(),
                        });
                        continue;
                    }
                    let start_transition = StatusTransition {
                        exp_id: latest.exp_id.clone(),
                        expected_from: ExperimentStatus::Queued,
                        to_status: ExperimentStatus::Running,
                        reason: "execution_started".to_owned(),
                        exit_code: None,
                        os_pid: None,
                        now_ms: self.clock.now_epoch_ms(),
                    };
                    match self.store.transition_status(&start_transition) {
                        Ok(running) => {
                            self.record_acquired_lease(&lease);
                            self.spawn_experiment_task_inner(SpawnTaskParams {
                                record: running,
                                executor,
                                spawn_env,
                                already_running: true,
                                gpu_lease: Some(lease),
                                pending_capture_spec: Some(pending_spec),
                                guard,
                            });
                            promoted.push(latest.exp_id);
                        }
                        Err(_) => {
                            release_lease_blocking(
                                &self.gpu_lease_manager,
                                lease.exp_id.clone(),
                                lease.gpu_uuid.clone(),
                            )
                            .await;
                        }
                    }
                }
                GpuLeaseAcquisition::Busy => {
                    if let Some(spec) = pending_spec {
                        let mut guard = lock_unpoisoned(&self.queued_capture_specs);
                        guard.insert(latest.exp_id.clone(), spec);
                    }
                }
                GpuLeaseAcquisition::DegradedNoGpu { .. } | GpuLeaseAcquisition::NotRequested => {
                    let start_transition = StatusTransition {
                        exp_id: latest.exp_id.clone(),
                        expected_from: ExperimentStatus::Queued,
                        to_status: ExperimentStatus::Running,
                        reason: "execution_started".to_owned(),
                        exit_code: None,
                        os_pid: None,
                        now_ms: self.clock.now_epoch_ms(),
                    };
                    if let Ok(running) = self.store.transition_status(&start_transition) {
                        let spawn_env = running.env.clone();
                        self.spawn_experiment_task_inner(SpawnTaskParams {
                            record: running,
                            executor,
                            spawn_env,
                            already_running: true,
                            gpu_lease: None,
                            pending_capture_spec: Some(pending_spec),
                            guard,
                        });
                        promoted.push(latest.exp_id);
                    }
                }
                GpuLeaseAcquisition::InsufficientVram { .. } => {
                    cancel_queued_rejected_experiment(
                        &self.store,
                        &latest.exp_id,
                        "gpu.insufficient_vram",
                        self.clock.now_epoch_ms(),
                    );
                }
            }
        }
        promoted
    }

    async fn promote_queue_once(&self) -> Result<Vec<ExperimentId>, CoreError> {
        if self.shutting_down.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }
        let _guard = self.queue_promote_lock.lock().await;
        if self.shutting_down.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }
        let candidates: Vec<ExperimentRecord> = self
            .list_unspawned_queued_records()?
            .into_iter()
            .filter(|rec| matches!(rec.target, ExecTargetSpec::Local))
            .collect();
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let inventory = probe_gpu_fresh(&self.gpu_probe).await;
        let promoted = self
            .promote_candidates_with_inventory(&candidates, &inventory)
            .await;
        if !promoted.is_empty() {
            self.queue_notify.notify_waiters();
        }
        Ok(promoted)
    }

    fn spawn_experiment_task_inner(&self, params: SpawnTaskParams) {
        let SpawnTaskParams {
            record,
            executor,
            spawn_env,
            already_running,
            gpu_lease,
            pending_capture_spec,
            guard,
        } = params;
        let cancel_token = CancelToken::new();
        let finished = Arc::new(AtomicBool::new(false));
        let done = Arc::new(Notify::new());
        let entry = ActiveTaskEntry {
            cancel_token: cancel_token.clone(),
            finished: Arc::clone(&finished),
            done: Arc::clone(&done),
        };
        {
            let mut guard = lock_unpoisoned(&self.active_tasks);
            guard.insert(record.exp_id.clone(), entry);
        }

        let core = self.clone();

        tokio::spawn(async move {
            let _cleanup = ActiveTaskCleanup {
                exp_id: record.exp_id.clone(),
                active_tasks: Arc::clone(&core.active_tasks),
                finished,
                done,
            };
            let mut lease_hold = gpu_lease.map(|lease| {
                GpuLeaseHold::new(
                    Arc::clone(&core.gpu_lease_manager),
                    Arc::clone(&core.clock),
                    Arc::clone(&core.active_leases),
                    lease,
                )
            });
            let had_gpu_lease = lease_hold.is_some();

            if cancel_token.is_cancelled() {
                let now_ms = core.clock.now_epoch_ms();
                finalize_artifact_capture(
                    &core.store,
                    &core.config.workspace_root,
                    &core.artifact_captures,
                    &core.artifact_deltas,
                    &record.exp_id,
                    now_ms,
                )
                .await;
                let expected_from = if already_running {
                    ExperimentStatus::Running
                } else {
                    ExperimentStatus::Queued
                };
                let _ = core.store.transition_status(&StatusTransition {
                    exp_id: record.exp_id.clone(),
                    expected_from,
                    to_status: ExperimentStatus::Cancelled,
                    reason: "cancelled_before_start".to_owned(),
                    exit_code: None,
                    os_pid: None,
                    now_ms,
                });
                if let Some(hold) = lease_hold.as_mut() {
                    hold.release_async().await;
                }
                if had_gpu_lease {
                    core.queue_notify.notify_waiters();
                    if !core.shutting_down.load(Ordering::Acquire) {
                        let _ = core.promote_queue_once().await;
                    }
                }
                return;
            }

            if !already_running {
                let start_transition = StatusTransition {
                    exp_id: record.exp_id.clone(),
                    expected_from: ExperimentStatus::Queued,
                    to_status: ExperimentStatus::Running,
                    reason: "execution_started".to_owned(),
                    exit_code: None,
                    os_pid: None,
                    now_ms: core.clock.now_epoch_ms(),
                };
                if core.store.transition_status(&start_transition).is_err() {
                    {
                        let mut guard = lock_unpoisoned(&core.artifact_captures);
                        guard.remove(&record.exp_id);
                    }
                    if let Some(hold) = lease_hold.as_mut() {
                        hold.release_async().await;
                    }
                    if had_gpu_lease {
                        core.queue_notify.notify_waiters();
                        if !core.shutting_down.load(Ordering::Acquire) {
                            let _ = core.promote_queue_once().await;
                        }
                    }
                    return;
                }
            }

            if let Some(requested_spec) = pending_capture_spec {
                prepare_artifact_capture_into(
                    &core.config.workspace_root,
                    &core.artifact_captures,
                    &record.exp_id,
                    &record.command,
                    &record.target,
                    requested_spec.as_ref(),
                )
                .await;
            }

            let (artifact_ref, raw_log_path) =
                build_raw_log_artifact_paths(&core.config, &record.exp_id);
            let streaming_sink = Arc::new(StreamingLogSink::new(StreamingLogSinkInit {
                exp_id: record.exp_id.clone(),
                store: Arc::clone(&core.store),
                log_processor: Arc::clone(&core.log_processor),
                clock: Arc::clone(&core.clock),
                artifact_ref,
                raw_log_path,
                framing: StreamFramingConfig {
                    flush_bytes: core.config.stream_flush_bytes,
                    flush_interval_ms: core.config.stream_flush_interval_ms,
                    max_raw_artifact_bytes: core.config.max_raw_artifact_bytes,
                },
                cancel_token: cancel_token.clone(),
                guard,
            }));
            let sink: Arc<dyn LogStreamSink> =
                Arc::clone(&streaming_sink) as Arc<dyn LogStreamSink>;

            let exec_request = ExecRequest {
                exp_id: record.exp_id.clone(),
                workspace_root: core.config.workspace_root.clone(),
                cwd_rel: record.cwd_rel.clone(),
                command: record.command.clone(),
                env: spawn_env,
                target: record.target.clone(),
                timeout_secs: record.timeout_secs,
            };

            let flush_ticker = FlushTickerGuard::spawn(
                Arc::clone(&streaming_sink),
                core.config.stream_flush_interval_ms,
            );

            let outcome = executor
                .execute(&exec_request, cancel_token.clone(), sink)
                .await;

            flush_ticker.stop().await;
            match &outcome {
                Err(CoreError::ExecutionTimeout { timeout_secs }) => {
                    let diag = format!(
                        "[siftrun] execution_timeout: exceeded timeout_secs={timeout_secs}\n"
                    );
                    streaming_sink.emit_diagnostic_stderr(&diag);
                }
                Err(err) if !cancel_token.is_cancelled() => {
                    let diag = format!(
                        "[siftrun] execution_error: {}\n",
                        truncate_utf8_bytes(&err.to_string(), MAX_REASON_LEN)
                    );
                    streaming_sink.emit_diagnostic_stderr(&diag);
                }
                Ok(exec_outcome) if exec_outcome.termination == ExecTermination::TimedOut => {
                    let diag = format!(
                        "[siftrun] execution_timeout: exceeded timeout_secs={}\n",
                        record.timeout_secs
                    );
                    streaming_sink.emit_diagnostic_stderr(&diag);
                }
                Ok(exec_outcome)
                    if exec_outcome.termination == ExecTermination::Completed
                        && exec_outcome.exit_code != Some(0)
                        && !cancel_token.is_cancelled()
                        && !streaming_sink.had_output() =>
                {
                    let diag = match (
                        exec_outcome.exit_code,
                        describe_silent_exit_hint(exec_outcome.exit_code),
                    ) {
                        (Some(code), Some(hint)) => format!(
                            "[siftrun] process exited silently with exit_code={code} ({hint}; no stdout/stderr output)\n"
                        ),
                        (code, _) => {
                            let code_label =
                                code.map_or_else(|| "unknown".to_owned(), |c| c.to_string());
                            format!(
                                "[siftrun] process exited silently with exit_code={code_label} (no stdout/stderr output)\n"
                            )
                        }
                    };
                    streaming_sink.emit_diagnostic_stderr(&diag);
                }
                _ => {}
            }
            streaming_sink.finish();

            let triggered_verdict = streaming_sink.guard_verdict();
            let (to_status, reason, exit_code, os_pid) =
                if let Some(ref verdict) = triggered_verdict {
                    let (observed_exit_code, observed_os_pid) = match &outcome {
                        Ok(exec_outcome) => (exec_outcome.exit_code, exec_outcome.os_pid),
                        Err(_) => (None, None),
                    };
                    match verdict.trigger {
                        GuardTrigger::TargetReached => (
                            ExperimentStatus::Succeeded,
                            guard_trigger_reason(verdict.trigger).to_owned(),
                            observed_exit_code.or(Some(0)),
                            observed_os_pid,
                        ),
                        GuardTrigger::NonFinite | GuardTrigger::Plateau => (
                            ExperimentStatus::Cancelled,
                            guard_trigger_reason(verdict.trigger).to_owned(),
                            observed_exit_code,
                            observed_os_pid,
                        ),
                    }
                } else {
                    match outcome {
                        Ok(exec_outcome) => match exec_outcome.termination {
                            ExecTermination::Cancelled => (
                                ExperimentStatus::Cancelled,
                                "cancelled".to_owned(),
                                exec_outcome.exit_code,
                                exec_outcome.os_pid,
                            ),
                            ExecTermination::TimedOut => (
                                ExperimentStatus::TimedOut,
                                "execution_timeout".to_owned(),
                                exec_outcome.exit_code,
                                exec_outcome.os_pid,
                            ),
                            ExecTermination::Completed => {
                                if cancel_token.is_cancelled() {
                                    (
                                        ExperimentStatus::Cancelled,
                                        "cancelled".to_owned(),
                                        exec_outcome.exit_code,
                                        exec_outcome.os_pid,
                                    )
                                } else if exec_outcome.exit_code == Some(0) {
                                    (
                                        ExperimentStatus::Succeeded,
                                        "completed_zero_exit".to_owned(),
                                        exec_outcome.exit_code,
                                        exec_outcome.os_pid,
                                    )
                                } else {
                                    let code_label = exec_outcome
                                        .exit_code
                                        .map_or_else(|| "unknown".to_owned(), |c| c.to_string());
                                    (
                                        ExperimentStatus::Failed,
                                        format!("non_zero_exit:{code_label}"),
                                        exec_outcome.exit_code,
                                        exec_outcome.os_pid,
                                    )
                                }
                            }
                        },
                        Err(CoreError::ExecutionTimeout { timeout_secs }) => (
                            ExperimentStatus::TimedOut,
                            format!("execution_timeout:{timeout_secs}s"),
                            None,
                            None,
                        ),
                        Err(err) => {
                            if cancel_token.is_cancelled() {
                                (
                                    ExperimentStatus::Cancelled,
                                    "cancelled".to_owned(),
                                    None,
                                    None,
                                )
                            } else {
                                (
                                    ExperimentStatus::Failed,
                                    truncate_utf8_bytes(&err.to_string(), MAX_REASON_LEN),
                                    None,
                                    None,
                                )
                            }
                        }
                    }
                };

            let now_ms = core.clock.now_epoch_ms();
            finalize_artifact_capture(
                &core.store,
                &core.config.workspace_root,
                &core.artifact_captures,
                &core.artifact_deltas,
                &record.exp_id,
                now_ms,
            )
            .await;
            match core.store.transition_status(&StatusTransition {
                exp_id: record.exp_id.clone(),
                expected_from: ExperimentStatus::Running,
                to_status,
                reason,
                exit_code,
                os_pid,
                now_ms,
            }) {
                Ok(_) => {
                    if let Some(verdict) = triggered_verdict {
                        let mut cache = lock_unpoisoned(&core.guard_verdicts);
                        cache.insert(record.exp_id.clone(), verdict);
                    }
                }
                Err(CoreError::InvalidStateTransition { .. }) => {
                    let _ = core.store.get_experiment(&record.exp_id);
                }
                Err(_) => {}
            }
            if let Some(hold) = lease_hold.as_mut() {
                hold.release_async().await;
            }
            if had_gpu_lease {
                core.queue_notify.notify_waiters();
                if !core.shutting_down.load(Ordering::Acquire) {
                    let _ = core.promote_queue_once().await;
                }
            }
        });
    }
}

pub struct WorkerRuntime {
    store: Arc<dyn ExperimentStore>,
    executors: Arc<HashMap<ExecTargetKind, Arc<dyn CommandExecutor>>>,
    log_processor: Arc<dyn LogProcessor>,
    auditor: Arc<dyn PaperAuditor>,
    clock: Arc<dyn Clock>,
    config: Arc<WorkerConfig>,
    external_run_reader: Option<Arc<dyn ExternalRunReader>>,
    gpu_probe: Arc<dyn GpuProbe>,
    gpu_live_cache: GpuLiveCache,
    gpu_lease_manager: Arc<GpuLeaseManager>,
    queue_promote_lock: Arc<tokio::sync::Mutex<()>>,
    active_leases: Arc<Mutex<HashMap<ExperimentId, GpuLeaseView>>>,
    lease_history: Arc<Mutex<GpuLeaseHistoryCache>>,
    queued_capture_specs: Arc<Mutex<HashMap<ExperimentId, CaptureArtifactsSpec>>>,
    queue_notify: Arc<Notify>,
    shutting_down: Arc<AtomicBool>,
    active_tasks: Arc<Mutex<HashMap<ExperimentId, ActiveTaskEntry>>>,
    admitting_experiments: Arc<Mutex<HashSet<ExperimentId>>>,
    id_counter: AtomicU64,
    audit_cache: Mutex<Option<CachedWorkspaceAudit>>,
    audit_inflight: tokio::sync::Mutex<()>,
    last_emitted_audit_sig: Mutex<HashMap<PathBuf, u64>>,
    runtime_env_cache: Mutex<Option<RuntimeEnvSnapshot>>,
    artifact_captures: Arc<Mutex<HashMap<ExperimentId, PendingArtifactCapture>>>,
    artifact_deltas: Arc<Mutex<ArtifactDeltaCache>>,
    guard_verdicts: Arc<Mutex<GuardVerdictCache>>,
}

impl WorkerRuntime {
    pub fn new(
        store: Arc<dyn ExperimentStore>,
        executors: HashMap<ExecTargetKind, Arc<dyn CommandExecutor>>,
        log_processor: Arc<dyn LogProcessor>,
        auditor: Arc<dyn PaperAuditor>,
        clock: Arc<dyn Clock>,
        config: WorkerConfig,
    ) -> Result<Self, CoreError> {
        config.validate()?;
        let now_ms = clock.now_epoch_ms();
        let workspace_record = WorkspaceRecord {
            workspace_id: config.workspace.workspace_id.clone(),
            root_path: config.workspace_root.to_string_lossy().into_owned(),
            config_version: config.workspace.config_version,
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
        };
        store.ensure_workspace(&workspace_record)?;
        let gpu_lease_manager = Arc::new(GpuLeaseManager::new(&config.workspace_root));
        Ok(Self {
            store,
            executors: Arc::new(executors),
            log_processor,
            auditor,
            clock,
            config: Arc::new(config),
            external_run_reader: None,
            gpu_probe: Arc::new(NoopGpuProbe),
            gpu_live_cache: GpuLiveCache::new(),
            gpu_lease_manager,
            queue_promote_lock: Arc::new(tokio::sync::Mutex::new(())),
            active_leases: Arc::new(Mutex::new(HashMap::new())),
            lease_history: Arc::new(Mutex::new(GpuLeaseHistoryCache::new())),
            queued_capture_specs: Arc::new(Mutex::new(HashMap::new())),
            queue_notify: Arc::new(Notify::new()),
            shutting_down: Arc::new(AtomicBool::new(false)),
            active_tasks: Arc::new(Mutex::new(HashMap::new())),
            admitting_experiments: Arc::new(Mutex::new(HashSet::new())),
            id_counter: AtomicU64::new(1),
            audit_cache: Mutex::new(None),
            audit_inflight: tokio::sync::Mutex::new(()),
            last_emitted_audit_sig: Mutex::new(HashMap::new()),
            runtime_env_cache: Mutex::new(None),
            artifact_captures: Arc::new(Mutex::new(HashMap::new())),
            artifact_deltas: Arc::new(Mutex::new(ArtifactDeltaCache::new())),
            guard_verdicts: Arc::new(Mutex::new(GuardVerdictCache::new())),
        })
    }

    pub fn with_external_run_reader(mut self, reader: Arc<dyn ExternalRunReader>) -> Self {
        self.external_run_reader = Some(reader);
        self
    }

    pub fn with_gpu_probe(mut self, probe: Arc<dyn GpuProbe>) -> Self {
        self.gpu_probe = probe;
        self
    }

    pub async fn promote_queue_once(&self) -> Result<Vec<ExperimentId>, CoreError> {
        self.execution_core().promote_queue_once().await
    }

    fn execution_core(&self) -> QueueExecutionCore {
        QueueExecutionCore {
            store: Arc::clone(&self.store),
            executors: Arc::clone(&self.executors),
            log_processor: Arc::clone(&self.log_processor),
            clock: Arc::clone(&self.clock),
            config: Arc::clone(&self.config),
            active_tasks: Arc::clone(&self.active_tasks),
            admitting_experiments: Arc::clone(&self.admitting_experiments),
            artifact_captures: Arc::clone(&self.artifact_captures),
            artifact_deltas: Arc::clone(&self.artifact_deltas),
            guard_verdicts: Arc::clone(&self.guard_verdicts),
            gpu_probe: Arc::clone(&self.gpu_probe),
            gpu_lease_manager: Arc::clone(&self.gpu_lease_manager),
            queue_promote_lock: Arc::clone(&self.queue_promote_lock),
            active_leases: Arc::clone(&self.active_leases),
            lease_history: Arc::clone(&self.lease_history),
            queued_capture_specs: Arc::clone(&self.queued_capture_specs),
            queue_notify: Arc::clone(&self.queue_notify),
            shutting_down: Arc::clone(&self.shutting_down),
        }
    }

    pub fn config(&self) -> &WorkerConfig {
        self.config.as_ref()
    }

    pub fn recover_orphans(&self) -> Result<Vec<ExperimentId>, CoreError> {
        let now_ms = self.clock.now_epoch_ms();
        let recovered = self.store.mark_stale_running_as_orphaned(
            &self.config.workspace.workspace_id,
            None,
            "startup_orphan_recovery",
            now_ms,
        )?;
        let _ = self
            .gpu_lease_manager
            .list_active_leases(now_ms, |other_id| {
                is_experiment_terminal_or_missing(self.store.as_ref(), other_id)
            });
        Ok(recovered)
    }

    pub async fn wait_for_experiment(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<ExperimentRecord, CoreError> {
        let maybe_entry = {
            let guard = lock_unpoisoned(&self.active_tasks);
            guard.get(exp_id).cloned()
        };
        if let Some(entry) = maybe_entry {
            wait_for_entry(&entry).await;
        }
        self.store
            .get_experiment(exp_id)?
            .ok_or_else(|| CoreError::NotFound(format!("experiment not found: {exp_id}")))
    }

    pub async fn wait_for_experiment_bounded(
        &self,
        exp_id: &ExperimentId,
        wait_secs: u64,
    ) -> Result<ExperimentRecord, CoreError> {
        self.wait_for_experiment_for_duration(exp_id, Duration::from_secs(wait_secs))
            .await
    }

    pub async fn wait_for_experiment_for_duration(
        &self,
        exp_id: &ExperimentId,
        wait_dur: Duration,
    ) -> Result<ExperimentRecord, CoreError> {
        if !wait_dur.is_zero() {
            let deadline = Instant::now() + wait_dur;
            loop {
                let mut notified = std::pin::pin!(self.queue_notify.notified());
                notified.as_mut().enable();
                let maybe_entry = {
                    let guard = lock_unpoisoned(&self.active_tasks);
                    guard.get(exp_id).cloned()
                };
                if let Some(entry) = maybe_entry {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if !remaining.is_zero() {
                        let _ = tokio::time::timeout(remaining, wait_for_entry(&entry)).await;
                    }
                    break;
                }
                let current = self.store.get_experiment(exp_id)?.ok_or_else(|| {
                    CoreError::NotFound(format!("experiment not found: {exp_id}"))
                })?;
                if current.status != ExperimentStatus::Queued {
                    return Ok(current);
                }
                let _ = self.promote_queue_once().await;
                let after_promote = self.store.get_experiment(exp_id)?.ok_or_else(|| {
                    CoreError::NotFound(format!("experiment not found: {exp_id}"))
                })?;
                if after_promote.status.is_terminal() {
                    return Ok(after_promote);
                }
                let promoted_active = {
                    let guard = lock_unpoisoned(&self.active_tasks);
                    guard.contains_key(exp_id)
                };
                if promoted_active {
                    continue;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Ok(after_promote);
                }
                let tick = remaining.min(Duration::from_millis(QUEUE_WAIT_POLL_MS));
                let _ = tokio::time::timeout(tick, notified).await;
            }
        }
        self.store
            .get_experiment(exp_id)?
            .ok_or_else(|| CoreError::NotFound(format!("experiment not found: {exp_id}")))
    }

    fn cached_runtime_env_snapshot(&self) -> RuntimeEnvSnapshot {
        {
            let guard = lock_unpoisoned(&self.runtime_env_cache);
            if let Some(cached) = guard.as_ref() {
                return cached.clone();
            }
        }
        let snapshot = if tokio::runtime::Handle::try_current().is_ok() {
            probe_runtime_env_on_dedicated_thread()
        } else {
            probe_runtime_env_on_current_thread()
        };
        let mut guard = lock_unpoisoned(&self.runtime_env_cache);
        if let Some(cached) = guard.as_ref() {
            return cached.clone();
        }
        *guard = Some(snapshot.clone());
        snapshot
    }

    fn resolve_capture_spec(
        target: &ExecTargetSpec,
        command: &[String],
        requested: Option<&CaptureArtifactsSpec>,
    ) -> Option<CaptureArtifactsSpec> {
        if !matches!(target, ExecTargetSpec::Local) {
            return None;
        }
        match requested {
            Some(spec) => {
                if spec.max_entries == Some(0) {
                    None
                } else {
                    Some(spec.clone())
                }
            }
            None => {
                if is_inline_probe_command(command) {
                    None
                } else {
                    Some(CaptureArtifactsSpec::default())
                }
            }
        }
    }

    async fn prepare_artifact_capture(
        &self,
        exp_id: &ExperimentId,
        command: &[String],
        target: &ExecTargetSpec,
        requested: Option<&CaptureArtifactsSpec>,
    ) {
        prepare_artifact_capture_into(
            &self.config.workspace_root,
            &self.artifact_captures,
            exp_id,
            command,
            target,
            requested,
        )
        .await;
    }

    fn artifact_delta_for(&self, exp_id: &ExperimentId) -> Option<ArtifactDelta> {
        let guard = lock_unpoisoned(&self.artifact_deltas);
        guard.get(exp_id).cloned()
    }

    fn guard_verdict_for(&self, exp_id: &ExperimentId) -> Option<GuardVerdict> {
        {
            let guard = lock_unpoisoned(&self.guard_verdicts);
            if let Some(verdict) = guard.get(exp_id) {
                return Some(verdict);
            }
        }
        reconstruct_guard_verdict_from_store(self.store.as_ref(), exp_id)
    }

    async fn load_artifacts_tree(&self, latest_exp_id: Option<ExperimentId>) -> Vec<ArtifactEntry> {
        let store = Arc::clone(&self.store);
        let root = self.config.workspace_root.clone();
        let result = tokio::task::spawn_blocking(move || {
            let limit = u32::try_from(MAX_PERSISTED_ARTIFACTS).unwrap_or(u32::MAX);
            if let Some(exp_id) = latest_exp_id
                && let Ok(entries) = store.list_run_artifacts(&exp_id, limit)
                && !entries.is_empty()
            {
                return snapshot::workspace_tree_from_persisted(entries);
            }
            snapshot::walk_workspace_tree(&root)
        })
        .await;
        result.unwrap_or_default()
    }

    async fn capture_and_record_lineage(&self, record: &ExperimentRecord) {
        let store = Arc::clone(&self.store);
        let exp_id = record.exp_id.clone();
        let workspace_root = self.config.workspace_root.clone();
        let cwd_rel = record.cwd_rel.clone();
        let command = record.command.clone();
        let env = record.env.clone();
        let created_at_ms = record.created_at_ms;
        let _ = tokio::task::spawn_blocking(move || {
            let lineage = crate::lineage::capture_run_lineage(
                &exp_id,
                &workspace_root,
                &cwd_rel,
                &command,
                &env,
                created_at_ms,
            );
            let _ = store.record_run_lineage(&lineage);
        })
        .await;
    }

    fn build_inline_summary(
        &self,
        exp_id: &ExperimentId,
        max_data_bytes: Option<usize>,
    ) -> Option<LogAndMetricsData> {
        if max_data_bytes == Some(0) {
            return None;
        }
        self.query_log_and_metrics_with_budget(
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(INLINE_SUMMARY_LIMIT),
                compare_exp_ids: None,
                external_runs: None,
            },
            max_data_bytes,
        )
        .ok()
        .map(|outcome| outcome.data)
    }

    pub async fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::Release);
        self.queue_notify.notify_waiters();
        let entries: Vec<ActiveTaskEntry> = {
            let guard = lock_unpoisoned(&self.active_tasks);
            guard.values().cloned().collect()
        };
        for entry in &entries {
            entry.cancel_token.cancel();
        }
        for entry in &entries {
            let _ = tokio::time::timeout(
                Duration::from_millis(CANCEL_WAIT_TIMEOUT_MS),
                wait_for_entry(entry),
            )
            .await;
        }
    }

    pub async fn workspace_status(
        &self,
        request_id: RequestId,
        input: WorkspaceStatusInput,
    ) -> ResponseEnvelope<WorkspaceStatusData> {
        match self.workspace_status_inner(input).await {
            Ok((data, degraded)) => {
                if degraded {
                    ResponseEnvelope::degraded(TOOL_WORKSPACE_STATUS, request_id, data)
                } else {
                    ResponseEnvelope::ok(TOOL_WORKSPACE_STATUS, request_id, data)
                }
            }
            Err(err) => {
                ResponseEnvelope::err(TOOL_WORKSPACE_STATUS, request_id, err.to_structured())
            }
        }
    }

    pub async fn workspace_status_json(
        &self,
        request_id: RequestId,
        input: WorkspaceStatusInput,
    ) -> BoundedJson {
        self.workspace_status(request_id, input)
            .await
            .into_bounded_json()
    }

    async fn workspace_status_inner(
        &self,
        input: WorkspaceStatusInput,
    ) -> Result<(WorkspaceStatusData, bool), CoreError> {
        let limit = validate_bounded_limit(
            input.recent_limit,
            DEFAULT_RECENT_LIMIT,
            MAX_RECENT_LIMIT,
            "recent_limit",
        )?;
        let workspace_id = &self.config.workspace.workspace_id;
        let sqlite_schema_version = self.store.schema_version()?;
        let counts = self.store.workspace_counts(workspace_id)?;
        let recent_experiments = self.store.list_experiments(workspace_id, limit)?;
        let auditor = AuditorStatus {
            auditor_id: self.auditor.auditor_id().to_owned(),
            available: self.auditor.is_available(),
            mode: AuditMode::DeterministicStatic.as_str().to_owned(),
        };
        let degraded =
            counts.orphaned > 0 || (self.config.workspace.require_audit && !auditor.available);
        let runtime_env = if input.include_runtime_env == Some(true) {
            Some(self.cached_runtime_env_snapshot())
        } else {
            None
        };
        let artifacts_tree = if input.include_artifacts_tree == Some(true) {
            Some(
                self.load_artifacts_tree(
                    recent_experiments.first().map(|brief| brief.exp_id.clone()),
                )
                .await,
            )
        } else {
            None
        };
        let repro_brief = if input.include_repro_brief == Some(true) {
            let store = Arc::clone(&self.store);
            let brief_workspace_id = workspace_id.clone();
            let outcome = tokio::task::spawn_blocking(move || {
                build_repro_brief(store.as_ref(), &brief_workspace_id)
            })
            .await;
            match outcome {
                Ok(brief) => Some(brief?),
                Err(join_err) => {
                    return Err(CoreError::StorageFailure(format!(
                        "repro brief blocking task failed: {join_err}"
                    )));
                }
            }
        } else {
            None
        };
        let gpu_live = if input.include_gpu_live == Some(true) {
            Some(
                self.gpu_live_cache
                    .get_or_probe(&self.gpu_probe, &self.clock)
                    .await,
            )
        } else {
            None
        };
        let data = WorkspaceStatusData {
            workspace_id: workspace_id.clone(),
            sqlite_schema_version,
            config_version: self.config.workspace.config_version,
            counts,
            auditor,
            recent_experiments,
            runtime_env,
            artifacts_tree,
            repro_brief,
            gpu_live,
        };
        Ok((data, degraded))
    }

    pub async fn submit_experiment(
        &self,
        request_id: RequestId,
        input: ExpSubmitInput,
    ) -> ResponseEnvelope<ExpSubmitData> {
        match self.submit_experiment_inner(input).await {
            Ok((data, degraded)) => {
                if degraded {
                    ResponseEnvelope::degraded(TOOL_EXP_SUBMIT, request_id, data)
                } else {
                    ResponseEnvelope::ok(TOOL_EXP_SUBMIT, request_id, data)
                }
            }
            Err(err) => ResponseEnvelope::err(TOOL_EXP_SUBMIT, request_id, err.to_structured()),
        }
    }

    pub async fn submit_experiment_json(
        &self,
        request_id: RequestId,
        input: ExpSubmitInput,
    ) -> BoundedJson {
        self.submit_experiment(request_id, input)
            .await
            .into_bounded_json()
    }

    async fn admit_local_gpu_experiment(
        &self,
        record: &ExperimentRecord,
        policy: GpuPolicy,
        executor: Arc<dyn CommandExecutor>,
        capture_spec: Option<CaptureArtifactsSpec>,
        guard: Option<EarlyStopGuard>,
        admitting_guard: AdmittingGuard,
    ) -> Result<LocalGpuAdmission, CoreError> {
        let _promote_guard = self.queue_promote_lock.lock().await;
        let core = self.execution_core();
        if let Some(latest) = self.store.get_experiment(&record.exp_id)?
            && latest.status != ExperimentStatus::Queued
        {
            admitting_guard.release();
            let lease = core.recorded_lease_for(&record.exp_id);
            return Ok(LocalGpuAdmission::Started {
                status: latest.status,
                lease,
                degraded_gpu_reason: None,
            });
        }
        let inventory = probe_gpu_fresh(&self.gpu_probe).await;

        match check_policy_impossible_for_inventory(&policy, &inventory) {
            Ok(Some((required_mb, max_total_mb))) => {
                cancel_queued_rejected_experiment(
                    &self.store,
                    &record.exp_id,
                    "gpu.insufficient_vram",
                    self.clock.now_epoch_ms(),
                );
                admitting_guard.release();
                return Err(CoreError::ResourceBusy(format!(
                    "insufficient GPU VRAM: required {required_mb} MB, max total {max_total_mb} MB"
                )));
            }
            Err(err) => {
                cancel_queued_rejected_experiment(
                    &self.store,
                    &record.exp_id,
                    "gpu.invalid_pin",
                    self.clock.now_epoch_ms(),
                );
                admitting_guard.release();
                return Err(err);
            }
            Ok(None) => {}
        }

        let older_queued: Vec<ExperimentRecord> = core
            .list_unspawned_queued_records()?
            .into_iter()
            .filter(|cand| {
                matches!(cand.target, ExecTargetSpec::Local)
                    && (cand.created_at_ms, cand.exp_id.as_str())
                        < (record.created_at_ms, record.exp_id.as_str())
            })
            .collect();
        if !older_queued.is_empty() && !self.shutting_down.load(Ordering::Acquire) {
            let promoted = core
                .promote_candidates_with_inventory(&older_queued, &inventory)
                .await;
            if !promoted.is_empty() {
                self.queue_notify.notify_waiters();
            }
        }

        let acquisition = match acquire_lease_blocking(
            &self.gpu_lease_manager,
            &self.store,
            policy,
            inventory,
            record.exp_id.clone(),
            std::process::id(),
            self.clock.now_epoch_ms(),
        )
        .await
        {
            Ok(outcome) => outcome,
            Err(err) => {
                cancel_queued_rejected_experiment(
                    &self.store,
                    &record.exp_id,
                    "gpu.policy_rejected",
                    self.clock.now_epoch_ms(),
                );
                admitting_guard.release();
                return Err(err);
            }
        };

        match acquisition {
            GpuLeaseAcquisition::Acquired(lease) => {
                let mut spawn_env = record.env.clone();
                if let Err(err) = inject_gpu_env(&mut spawn_env, &policy, Some(lease.gpu_index)) {
                    release_lease_blocking(
                        &self.gpu_lease_manager,
                        lease.exp_id.clone(),
                        lease.gpu_uuid.clone(),
                    )
                    .await;
                    cancel_queued_rejected_experiment(
                        &self.store,
                        &record.exp_id,
                        "gpu.env_conflict",
                        self.clock.now_epoch_ms(),
                    );
                    admitting_guard.release();
                    return Err(err);
                }
                let running_record = match self.store.transition_status(&StatusTransition {
                    exp_id: record.exp_id.clone(),
                    expected_from: ExperimentStatus::Queued,
                    to_status: ExperimentStatus::Running,
                    reason: "execution_started".to_owned(),
                    exit_code: None,
                    os_pid: None,
                    now_ms: self.clock.now_epoch_ms(),
                }) {
                    Ok(updated) => updated,
                    Err(err) => {
                        release_lease_blocking(
                            &self.gpu_lease_manager,
                            lease.exp_id.clone(),
                            lease.gpu_uuid.clone(),
                        )
                        .await;
                        admitting_guard.release();
                        return Err(err);
                    }
                };
                let running_status = running_record.status;
                core.record_acquired_lease(&lease);
                core.spawn_experiment_task_inner(SpawnTaskParams {
                    record: running_record,
                    executor,
                    spawn_env,
                    already_running: true,
                    gpu_lease: Some(lease.clone()),
                    pending_capture_spec: Some(capture_spec),
                    guard,
                });
                admitting_guard.release();
                Ok(LocalGpuAdmission::Started {
                    status: running_status,
                    lease: Some(lease),
                    degraded_gpu_reason: None,
                })
            }
            GpuLeaseAcquisition::Busy => {
                if let Some(spec) = capture_spec {
                    let mut guard = lock_unpoisoned(&self.queued_capture_specs);
                    guard.insert(record.exp_id.clone(), spec);
                }
                admitting_guard.release();
                let queue_position = core.queue_position_for(&record.exp_id)?;
                Ok(LocalGpuAdmission::Queued { queue_position })
            }
            GpuLeaseAcquisition::DegradedNoGpu { reason } => {
                let running_record = self.store.transition_status(&StatusTransition {
                    exp_id: record.exp_id.clone(),
                    expected_from: ExperimentStatus::Queued,
                    to_status: ExperimentStatus::Running,
                    reason: "execution_started".to_owned(),
                    exit_code: None,
                    os_pid: None,
                    now_ms: self.clock.now_epoch_ms(),
                })?;
                let running_status = running_record.status;
                core.spawn_experiment_task_inner(SpawnTaskParams {
                    record: running_record,
                    executor,
                    spawn_env: record.env.clone(),
                    already_running: true,
                    gpu_lease: None,
                    pending_capture_spec: Some(capture_spec),
                    guard,
                });
                admitting_guard.release();
                Ok(LocalGpuAdmission::Started {
                    status: running_status,
                    lease: None,
                    degraded_gpu_reason: Some(reason),
                })
            }
            GpuLeaseAcquisition::InsufficientVram {
                required_mb,
                max_total_mb,
            } => {
                cancel_queued_rejected_experiment(
                    &self.store,
                    &record.exp_id,
                    "gpu.insufficient_vram",
                    self.clock.now_epoch_ms(),
                );
                admitting_guard.release();
                Err(CoreError::ResourceBusy(format!(
                    "insufficient GPU VRAM: required {required_mb} MB, max total {max_total_mb} MB"
                )))
            }
            GpuLeaseAcquisition::NotRequested => {
                let running_record = self.store.transition_status(&StatusTransition {
                    exp_id: record.exp_id.clone(),
                    expected_from: ExperimentStatus::Queued,
                    to_status: ExperimentStatus::Running,
                    reason: "execution_started".to_owned(),
                    exit_code: None,
                    os_pid: None,
                    now_ms: self.clock.now_epoch_ms(),
                })?;
                let running_status = running_record.status;
                core.spawn_experiment_task_inner(SpawnTaskParams {
                    record: running_record,
                    executor,
                    spawn_env: record.env.clone(),
                    already_running: true,
                    gpu_lease: None,
                    pending_capture_spec: Some(capture_spec),
                    guard,
                });
                admitting_guard.release();
                Ok(LocalGpuAdmission::Started {
                    status: running_status,
                    lease: None,
                    degraded_gpu_reason: None,
                })
            }
        }
    }

    async fn submit_experiment_inner(
        &self,
        input: ExpSubmitInput,
    ) -> Result<(ExpSubmitData, bool), CoreError> {
        let rpc_started = Instant::now();
        input.validate()?;
        let capture_spec = input.capture_artifacts.clone();
        let submitted_guard = input.guard.clone();
        let gpu_policy = input.gpu_policy;
        let name = validate_experiment_name(&input.name)?.to_owned();
        if input.command.is_empty() || input.command[0].trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "command argv must not be empty".to_owned(),
            ));
        }
        let cwd_rel = match input.cwd_rel.as_deref() {
            Some(path) => validate_relative_path(path)?,
            None => ".".to_owned(),
        };
        validate_env_map(&input.env)?;
        if let Some(ref policy) = gpu_policy
            && *policy != GpuPolicy::None
        {
            validate_gpu_env_conflicts(&input.env, policy)?;
        }
        let timeout_secs = validate_timeout_secs(
            input
                .timeout_secs
                .unwrap_or(self.config.workspace.default_timeout_secs),
        )?;
        let wait_secs = validate_wait_secs(input.wait_secs)?;
        let idempotency_key = validate_optional_idempotency_key(input.idempotency_key)?;
        validate_target_spec(&input.target)?;
        let executor = self.executor_for_target(&input.target)?;

        if let Some(ref key) = idempotency_key
            && let Some(existing) = self
                .store
                .find_by_idempotency_key(&self.config.workspace.workspace_id, key)?
        {
            return self
                .build_deduplicated_submit_response(existing, wait_secs, rpc_started)
                .await;
        }

        let auto_skip_inline_probe = input.run_audit.is_none()
            && !self.config.workspace.require_audit
            && is_inline_probe_command(&input.command);
        let run_audit = if auto_skip_inline_probe {
            false
        } else {
            input.run_audit.unwrap_or(true)
        };
        let mut audit_unchanged = false;
        let mut audit_rollback_sig: Option<(PathBuf, u64)> = None;
        let (audit_summary, audit_record_summary, mut degraded, blocked_by_audit_fail) =
            if run_audit {
                let evaluation = self.evaluate_pre_exec_audit_cached(&cwd_rel).await?;
                let audit_dir = self.audit_target_dir(&cwd_rel);
                let outcome = evaluation.outcome;
                let (omit_summary, rollback_sig) = self.synchronize_emitted_audit_signature(
                    &audit_dir,
                    &outcome,
                    evaluation.has_workspace_fingerprint,
                    input.run_audit.is_none(),
                );
                audit_rollback_sig = rollback_sig;
                audit_unchanged = omit_summary;
                let full_summary = outcome.summary;
                let response_summary = if omit_summary {
                    None
                } else {
                    Some(full_summary.clone())
                };
                (
                    response_summary,
                    Some(full_summary),
                    outcome.degraded,
                    outcome.blocked_by_audit_fail,
                )
            } else {
                (None, None, false, false)
            };

        let exp_id = match self.allocate_experiment_id() {
            Ok(exp_id) => exp_id,
            Err(err) => {
                self.rollback_emitted_audit_signature(audit_rollback_sig.as_ref());
                return Err(err);
            }
        };
        let admitting_guard =
            AdmittingGuard::new(Arc::clone(&self.admitting_experiments), exp_id.clone());
        let now_ms = self.clock.now_epoch_ms();
        let new_exp = NewExperiment {
            exp_id,
            workspace_id: self.config.workspace.workspace_id.clone(),
            name,
            idempotency_key: idempotency_key.clone(),
            command: input.command,
            cwd_rel,
            env: input.env,
            target: input.target,
            timeout_secs,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: now_ms,
        };

        let record = match self.store.create_experiment(&new_exp) {
            Ok(created) => created,
            Err(err) => {
                self.rollback_emitted_audit_signature(audit_rollback_sig.as_ref());
                if let Some(ref key) = idempotency_key
                    && let Some(existing) = self
                        .store
                        .find_by_idempotency_key(&self.config.workspace.workspace_id, key)?
                {
                    return self
                        .build_deduplicated_submit_response(existing, wait_secs, rpc_started)
                        .await;
                }
                return Err(err);
            }
        };

        if let Some(ref policy) = gpu_policy
            && let Err(err) = persist_experiment_gpu_policy(&self.store, &record.exp_id, policy)
        {
            self.rollback_emitted_audit_signature(audit_rollback_sig.as_ref());
            return Err(err);
        }

        if let Some(ref summary) = audit_record_summary
            && let Err(err) =
                self.store
                    .record_audit(&record.exp_id, summary, self.clock.now_epoch_ms())
        {
            self.rollback_emitted_audit_signature(audit_rollback_sig.as_ref());
            return Err(err);
        }

        if let Some(ref guard) = submitted_guard
            && let Err(err) = self.store.set_experiment_guard(&record.exp_id, Some(guard))
            && !is_unsupported_store_error(&err)
        {
            self.rollback_emitted_audit_signature(audit_rollback_sig.as_ref());
            return Err(err);
        }

        self.capture_and_record_lineage(&record).await;

        if blocked_by_audit_fail {
            let failed_record = self.store.transition_status(&StatusTransition {
                exp_id: record.exp_id.clone(),
                expected_from: ExperimentStatus::Queued,
                to_status: ExperimentStatus::Failed,
                reason: "audit_failed".to_owned(),
                exit_code: None,
                os_pid: None,
                now_ms: self.clock.now_epoch_ms(),
            })?;
            return Ok((
                ExpSubmitData {
                    exp_id: failed_record.exp_id,
                    status: failed_record.status,
                    deduplicated: false,
                    audit_summary,
                    exit_code: None,
                    summary: None,
                    artifact_delta: None,
                    guard_verdict: None,
                    queue_position: None,
                    gpu_lease: None,
                    next_hint: "inspect audit_summary findings before retrying".to_owned(),
                },
                true,
            ));
        }

        let mut degraded_gpu_reason: Option<String> = None;
        let mut initial_lease: Option<GpuLeaseView> = None;
        let mut initial_status = record.status;

        if matches!(record.target, ExecTargetSpec::Local)
            && let Some(policy) = gpu_policy
            && policy != GpuPolicy::None
        {
            match self
                .admit_local_gpu_experiment(
                    &record,
                    policy,
                    executor,
                    capture_spec,
                    submitted_guard,
                    admitting_guard,
                )
                .await?
            {
                LocalGpuAdmission::Started {
                    status,
                    lease,
                    degraded_gpu_reason: reason,
                } => {
                    initial_status = status;
                    initial_lease = lease;
                    if let Some(reason_text) = reason {
                        degraded = true;
                        degraded_gpu_reason = Some(reason_text);
                    }
                }
                LocalGpuAdmission::Queued { queue_position } => {
                    if wait_secs == 0 {
                        return Ok((
                            ExpSubmitData {
                                exp_id: record.exp_id,
                                status: ExperimentStatus::Queued,
                                deduplicated: false,
                                audit_summary,
                                exit_code: None,
                                summary: None,
                                artifact_delta: None,
                                guard_verdict: None,
                                queue_position,
                                gpu_lease: None,
                                next_hint: submit_next_hint(QUEUED_GPU_NEXT_HINT, audit_unchanged),
                            },
                            degraded,
                        ));
                    }
                    let wait_dur = remaining_safe_wait_duration(wait_secs, rpc_started.elapsed());
                    let final_rec = self
                        .wait_for_experiment_for_duration(&record.exp_id, wait_dur)
                        .await?;
                    let core = self.execution_core();
                    let observed_lease = core.recorded_lease_for(&final_rec.exp_id);
                    if final_rec.status.is_terminal() {
                        let artifact_delta = self.artifact_delta_for(&final_rec.exp_id);
                        let guard_verdict = self.guard_verdict_for(&final_rec.exp_id);
                        let mut outer = ExpSubmitData {
                            exp_id: final_rec.exp_id.clone(),
                            status: final_rec.status,
                            deduplicated: false,
                            audit_summary: cobudget_audit_summary_for_inline(audit_summary),
                            exit_code: final_rec.exit_code,
                            summary: None,
                            artifact_delta,
                            guard_verdict,
                            queue_position: None,
                            gpu_lease: observed_lease,
                            next_hint: submit_next_hint(TERMINAL_NEXT_HINT, audit_unchanged),
                        };
                        let budget = compute_inline_summary_budget(&outer);
                        outer.summary = self.build_inline_summary(&final_rec.exp_id, Some(budget));
                        return Ok((outer, degraded));
                    }
                    if final_rec.status == ExperimentStatus::Queued {
                        let latest_pos = core.queue_position_for(&final_rec.exp_id)?;
                        return Ok((
                            ExpSubmitData {
                                exp_id: final_rec.exp_id,
                                status: ExperimentStatus::Queued,
                                deduplicated: false,
                                audit_summary,
                                exit_code: None,
                                summary: None,
                                artifact_delta: None,
                                guard_verdict: None,
                                queue_position: latest_pos,
                                gpu_lease: None,
                                next_hint: submit_next_hint(QUEUED_GPU_NEXT_HINT, audit_unchanged),
                            },
                            degraded,
                        ));
                    }
                    return Ok((
                        ExpSubmitData {
                            exp_id: final_rec.exp_id,
                            status: final_rec.status,
                            deduplicated: false,
                            audit_summary,
                            exit_code: None,
                            summary: None,
                            artifact_delta: None,
                            guard_verdict: None,
                            queue_position: None,
                            gpu_lease: observed_lease,
                            next_hint: submit_next_hint(STILL_RUNNING_NEXT_HINT, audit_unchanged),
                        },
                        degraded,
                    ));
                }
            }
        } else {
            self.prepare_artifact_capture(
                &record.exp_id,
                &record.command,
                &record.target,
                capture_spec.as_ref(),
            )
            .await;
            self.spawn_experiment_task(record.clone(), executor, submitted_guard);
            admitting_guard.release();
        }

        let format_hint = |base: &str| match degraded_gpu_reason.as_deref() {
            Some(reason) => format_degraded_gpu_hint(base, reason, audit_unchanged),
            None => submit_next_hint(base, audit_unchanged),
        };

        if wait_secs == 0 {
            return Ok((
                ExpSubmitData {
                    exp_id: record.exp_id,
                    status: initial_status,
                    deduplicated: false,
                    audit_summary,
                    exit_code: None,
                    summary: None,
                    artifact_delta: None,
                    guard_verdict: None,
                    queue_position: None,
                    gpu_lease: initial_lease,
                    next_hint: format_hint(DEFAULT_SUBMIT_NEXT_HINT),
                },
                degraded,
            ));
        }

        let wait_dur = remaining_safe_wait_duration(wait_secs, rpc_started.elapsed());
        let final_rec = self
            .wait_for_experiment_for_duration(&record.exp_id, wait_dur)
            .await?;
        let final_lease =
            initial_lease.or_else(|| self.execution_core().recorded_lease_for(&final_rec.exp_id));
        if final_rec.status.is_terminal() {
            let artifact_delta = self.artifact_delta_for(&final_rec.exp_id);
            let guard_verdict = self.guard_verdict_for(&final_rec.exp_id);
            let mut outer = ExpSubmitData {
                exp_id: final_rec.exp_id.clone(),
                status: final_rec.status,
                deduplicated: false,
                audit_summary: cobudget_audit_summary_for_inline(audit_summary),
                exit_code: final_rec.exit_code,
                summary: None,
                artifact_delta,
                guard_verdict,
                queue_position: None,
                gpu_lease: final_lease,
                next_hint: format_hint(TERMINAL_NEXT_HINT),
            };
            let budget = compute_inline_summary_budget(&outer);
            outer.summary = self.build_inline_summary(&final_rec.exp_id, Some(budget));
            return Ok((outer, degraded));
        }

        Ok((
            ExpSubmitData {
                exp_id: final_rec.exp_id,
                status: final_rec.status,
                deduplicated: false,
                audit_summary,
                exit_code: None,
                summary: None,
                artifact_delta: None,
                guard_verdict: None,
                queue_position: None,
                gpu_lease: final_lease,
                next_hint: format_hint(STILL_RUNNING_NEXT_HINT),
            },
            degraded,
        ))
    }

    async fn build_deduplicated_submit_response(
        &self,
        existing: ExperimentRecord,
        wait_secs: u64,
        rpc_started: Instant,
    ) -> Result<(ExpSubmitData, bool), CoreError> {
        let core = self.execution_core();
        if wait_secs == 0 {
            let audit_summary = self.store.get_latest_audit(&existing.exp_id)?;
            let guard_verdict = if existing.status.is_terminal() {
                self.guard_verdict_for(&existing.exp_id)
            } else {
                None
            };
            let queue_position = if existing.status == ExperimentStatus::Queued {
                core.queue_position_for(&existing.exp_id)?
            } else {
                None
            };
            let gpu_lease = if existing.status == ExperimentStatus::Running {
                core.active_or_disk_lease_for(&existing.exp_id).await
            } else {
                None
            };
            return Ok((
                ExpSubmitData {
                    exp_id: existing.exp_id,
                    status: existing.status,
                    deduplicated: true,
                    audit_summary,
                    exit_code: None,
                    summary: None,
                    artifact_delta: None,
                    guard_verdict,
                    queue_position,
                    gpu_lease,
                    next_hint: DEFAULT_SUBMIT_NEXT_HINT.to_owned(),
                },
                false,
            ));
        }

        let wait_dur = remaining_safe_wait_duration(wait_secs, rpc_started.elapsed());
        let final_rec = self
            .wait_for_experiment_for_duration(&existing.exp_id, wait_dur)
            .await?;
        let audit_summary = self.store.get_latest_audit(&final_rec.exp_id)?;
        let gpu_lease = core.recorded_lease_for(&final_rec.exp_id);
        if final_rec.status.is_terminal() {
            let artifact_delta = self.artifact_delta_for(&final_rec.exp_id);
            let guard_verdict = self.guard_verdict_for(&final_rec.exp_id);
            let mut outer = ExpSubmitData {
                exp_id: final_rec.exp_id.clone(),
                status: final_rec.status,
                deduplicated: true,
                audit_summary: cobudget_audit_summary_for_inline(audit_summary),
                exit_code: final_rec.exit_code,
                summary: None,
                artifact_delta,
                guard_verdict,
                queue_position: None,
                gpu_lease,
                next_hint: TERMINAL_NEXT_HINT.to_owned(),
            };
            let budget = compute_inline_summary_budget(&outer);
            outer.summary = self.build_inline_summary(&final_rec.exp_id, Some(budget));
            return Ok((outer, false));
        }
        let queue_position = if final_rec.status == ExperimentStatus::Queued {
            core.queue_position_for(&final_rec.exp_id)?
        } else {
            None
        };
        Ok((
            ExpSubmitData {
                exp_id: final_rec.exp_id,
                status: final_rec.status,
                deduplicated: true,
                audit_summary,
                exit_code: None,
                summary: None,
                artifact_delta: None,
                guard_verdict: None,
                queue_position,
                gpu_lease,
                next_hint: STILL_RUNNING_NEXT_HINT.to_owned(),
            },
            false,
        ))
    }

    fn audit_target_dir(&self, cwd_rel: &str) -> PathBuf {
        if cwd_rel == "." {
            self.config.workspace_root.clone()
        } else {
            self.config.workspace_root.join(cwd_rel)
        }
    }

    fn synchronize_emitted_audit_signature(
        &self,
        audit_dir: &Path,
        outcome: &PreExecAuditOutcome,
        has_workspace_fingerprint: bool,
        allow_omit_when_same: bool,
    ) -> (bool, Option<(PathBuf, u64)>) {
        let signature = audit_findings_signature(&outcome.summary);
        let eligible_verdict = matches!(
            outcome.summary.verdict,
            AuditVerdict::Pass | AuditVerdict::Warn
        ) && !outcome.blocked_by_audit_fail;
        let mut guard = lock_unpoisoned(&self.last_emitted_audit_sig);
        if eligible_verdict {
            let expected = (audit_dir.to_path_buf(), signature);
            let already_emitted = guard.get(audit_dir).copied() == Some(signature);
            if has_workspace_fingerprint && allow_omit_when_same && already_emitted {
                return (true, Some(expected));
            }
            guard.insert(audit_dir.to_path_buf(), signature);
            return (false, Some(expected));
        }
        guard.remove(audit_dir);
        (false, None)
    }

    fn clear_last_emitted_audit_sig_for_dir(&self, audit_dir: &Path) {
        let mut guard = lock_unpoisoned(&self.last_emitted_audit_sig);
        guard.remove(audit_dir);
    }

    fn rollback_emitted_audit_signature(&self, expected: Option<&(PathBuf, u64)>) {
        let Some((audit_dir, signature)) = expected else {
            return;
        };
        let mut guard = lock_unpoisoned(&self.last_emitted_audit_sig);
        if guard.get(audit_dir).copied() == Some(*signature) {
            guard.remove(audit_dir);
        }
    }

    fn should_suppress_status_audit_summary(
        &self,
        audit_dir: &Path,
        summary: &AuditSummary,
    ) -> bool {
        let eligible_verdict = matches!(summary.verdict, AuditVerdict::Pass | AuditVerdict::Warn);
        let signature = audit_findings_signature(summary);
        let mut guard = lock_unpoisoned(&self.last_emitted_audit_sig);
        if eligible_verdict {
            if guard.get(audit_dir).copied() == Some(signature) {
                return true;
            }
            guard.insert(audit_dir.to_path_buf(), signature);
            return false;
        }
        guard.remove(audit_dir);
        false
    }

    async fn evaluate_pre_exec_audit_cached(
        &self,
        cwd_rel: &str,
    ) -> Result<AuditEvaluation, CoreError> {
        let _inflight = self.audit_inflight.lock().await;
        let audit_dir = self.audit_target_dir(cwd_rel);
        let fingerprint = compute_workspace_source_fingerprint(&audit_dir);
        let has_workspace_fingerprint = fingerprint.is_some();
        if let Some((fp_hash, _)) = fingerprint {
            let guard = lock_unpoisoned(&self.audit_cache);
            if let Some(cached) = guard.as_ref()
                && cached.audit_dir == audit_dir
                && cached.fingerprint == fp_hash
            {
                return Ok(AuditEvaluation {
                    outcome: cached.outcome.clone(),
                    has_workspace_fingerprint,
                });
            }
        }
        let outcome = match self.evaluate_pre_exec_audit(cwd_rel).await {
            Ok(outcome) => outcome,
            Err(err) => {
                if matches!(err, CoreError::AuditorUnavailable(_)) {
                    self.clear_last_emitted_audit_sig_for_dir(&audit_dir);
                }
                return Err(err);
            }
        };
        if let Some((fp_hash, _)) = fingerprint
            && outcome.summary.verdict != AuditVerdict::Unavailable
        {
            let mut guard = lock_unpoisoned(&self.audit_cache);
            *guard = Some(CachedWorkspaceAudit {
                audit_dir,
                fingerprint: fp_hash,
                outcome: outcome.clone(),
            });
        }
        Ok(AuditEvaluation {
            outcome,
            has_workspace_fingerprint,
        })
    }

    async fn evaluate_pre_exec_audit(
        &self,
        cwd_rel: &str,
    ) -> Result<PreExecAuditOutcome, CoreError> {
        let summary = self.run_pre_submit_audit(cwd_rel).await;
        let mut degraded = false;
        let mut blocked_by_audit_fail = false;
        match summary.verdict {
            AuditVerdict::Unavailable => {
                if self.config.workspace.require_audit {
                    let reason = summary
                        .degraded_reason
                        .clone()
                        .unwrap_or_else(|| "auditor_unavailable".to_owned());
                    return Err(CoreError::AuditorUnavailable(reason));
                }
                degraded = true;
            }
            AuditVerdict::Fail => {
                degraded = true;
                if self.config.workspace.require_audit {
                    blocked_by_audit_fail = true;
                }
            }
            AuditVerdict::Pass | AuditVerdict::Warn => {}
        }
        Ok(PreExecAuditOutcome {
            summary,
            degraded,
            blocked_by_audit_fail,
        })
    }

    async fn run_pre_submit_audit(&self, cwd_rel: &str) -> AuditSummary {
        let target_path = self.audit_target_dir(cwd_rel);
        let request = AuditRequest {
            workspace_root: self.config.workspace_root.clone(),
            target_paths: vec![target_path],
            mode: AuditMode::DeterministicStatic,
            timeout_ms: self.config.audit_timeout_ms,
        };
        let started_ms = self.clock.now_epoch_ms();
        let timeout_duration = Duration::from_millis(self.config.audit_timeout_ms);
        match tokio::time::timeout(timeout_duration, self.auditor.audit(&request)).await {
            Ok(Ok(mut summary)) => {
                summary.clamp_findings();
                summary
            }
            Ok(Err(err)) => {
                let elapsed_ms = self.elapsed_since(started_ms, 0);
                AuditSummary::unavailable(self.auditor.auditor_id(), err.to_string(), elapsed_ms)
            }
            Err(_) => {
                let elapsed_ms = self.elapsed_since(started_ms, self.config.audit_timeout_ms);
                AuditSummary::unavailable(
                    self.auditor.auditor_id(),
                    AUDIT_TIMEOUT_REASON,
                    elapsed_ms,
                )
            }
        }
    }

    pub async fn control_experiment(
        &self,
        request_id: RequestId,
        input: ExpControlInput,
    ) -> ResponseEnvelope<ExpControlData> {
        match self.control_experiment_inner(input).await {
            Ok((data, degraded)) => {
                if degraded {
                    ResponseEnvelope::degraded(TOOL_EXP_CONTROL, request_id, data)
                } else {
                    ResponseEnvelope::ok(TOOL_EXP_CONTROL, request_id, data)
                }
            }
            Err(err) => ResponseEnvelope::err(TOOL_EXP_CONTROL, request_id, err.to_structured()),
        }
    }

    pub async fn control_experiment_json(
        &self,
        request_id: RequestId,
        input: ExpControlInput,
    ) -> BoundedJson {
        self.control_experiment(request_id, input)
            .await
            .into_bounded_json()
    }

    async fn control_experiment_inner(
        &self,
        input: ExpControlInput,
    ) -> Result<(ExpControlData, bool), CoreError> {
        let rpc_started = Instant::now();
        let reason = validate_optional_reason(input.reason)?;
        let wait_secs = validate_wait_secs(input.wait_secs)?;
        match input.action {
            ControlAction::Status => {
                let exp_id = require_exp_id(input.exp_id, "status")?;
                let initial = self.store.get_experiment(&exp_id)?.ok_or_else(|| {
                    CoreError::NotFound(format!("experiment not found: {exp_id}"))
                })?;
                let record = if wait_secs > 0 {
                    let wait_dur = remaining_safe_wait_duration(wait_secs, rpc_started.elapsed());
                    self.wait_for_experiment_for_duration(&exp_id, wait_dur)
                        .await?
                } else {
                    initial.clone()
                };
                let audit_summary = if wait_secs > 0 && !record.status.is_terminal() {
                    None
                } else {
                    match self.store.get_latest_audit(&exp_id)? {
                        Some(summary) => {
                            let audit_dir = self.audit_target_dir(&record.cwd_rel);
                            if self.should_suppress_status_audit_summary(&audit_dir, &summary) {
                                None
                            } else {
                                Some(summary)
                            }
                        }
                        None => None,
                    }
                };
                let attach_inline = wait_secs > 0 && record.status.is_terminal();
                let artifact_delta = if record.status.is_terminal() {
                    self.artifact_delta_for(&exp_id)
                } else {
                    None
                };
                let guard_verdict = if record.status.is_terminal() {
                    self.guard_verdict_for(&exp_id)
                } else {
                    None
                };
                let gpu_lease = if record.status == ExperimentStatus::Running {
                    self.execution_core()
                        .active_or_disk_lease_for(&exp_id)
                        .await
                } else {
                    None
                };
                let mut outer = ExpControlData {
                    action: ControlAction::Status,
                    exp_id: Some(record.exp_id),
                    previous_status: Some(initial.status),
                    current_status: Some(record.status),
                    new_exp_id: None,
                    exit_code: record.exit_code,
                    recovered_exp_ids: Vec::new(),
                    audit_summary: if attach_inline {
                        cobudget_audit_summary_for_inline(audit_summary)
                    } else {
                        audit_summary
                    },
                    summary: None,
                    artifact_delta,
                    guard_verdict,
                    queue: None,
                    gpu_lease,
                };
                if attach_inline {
                    let budget = compute_inline_summary_budget(&outer);
                    outer.summary = self.build_inline_summary(&exp_id, Some(budget));
                }
                Ok((outer, false))
            }
            ControlAction::Cancel => {
                let exp_id = require_exp_id(input.exp_id, "cancel")?;
                let cancel_reason = reason.unwrap_or_else(|| "cancelled_by_user".to_owned());
                let data = self.cancel_experiment_inner(exp_id, cancel_reason).await?;
                Ok((data, false))
            }
            ControlAction::Retry => {
                let exp_id = require_exp_id(input.exp_id, "retry")?;
                self.retry_experiment_inner(exp_id, wait_secs, rpc_started)
                    .await
            }
            ControlAction::RecoverOrphans => {
                let recover_reason =
                    reason.unwrap_or_else(|| "stale_running_recovered_as_orphaned".to_owned());
                if let Some(ref target_id) = input.exp_id {
                    let is_active = {
                        let guard = lock_unpoisoned(&self.active_tasks);
                        guard.contains_key(target_id)
                    };
                    if is_active {
                        return Err(CoreError::InvalidStateTransition {
                            from: ExperimentStatus::Running.to_string(),
                            to: ExperimentStatus::Orphaned.to_string(),
                            reason: "experiment is actively tracked by current worker runtime"
                                .to_owned(),
                        });
                    }
                }
                let recovered = self.store.mark_stale_running_as_orphaned(
                    &self.config.workspace.workspace_id,
                    input.exp_id.as_ref(),
                    &recover_reason,
                    self.clock.now_epoch_ms(),
                )?;
                let _ = list_active_leases_blocking(
                    &self.gpu_lease_manager,
                    &self.store,
                    self.clock.now_epoch_ms(),
                )
                .await?;
                let _ = self.promote_queue_once().await?;
                let (previous_status, current_status) = match input.exp_id.as_ref() {
                    Some(target_id) if recovered.contains(target_id) => (
                        Some(ExperimentStatus::Running),
                        Some(ExperimentStatus::Orphaned),
                    ),
                    _ => (None, None),
                };
                Ok((
                    ExpControlData {
                        action: ControlAction::RecoverOrphans,
                        exp_id: input.exp_id,
                        previous_status,
                        current_status,
                        new_exp_id: None,
                        exit_code: None,
                        recovered_exp_ids: recovered,
                        audit_summary: None,
                        summary: None,
                        artifact_delta: None,
                        guard_verdict: None,
                        queue: None,
                        gpu_lease: None,
                    },
                    false,
                ))
            }
            ControlAction::Queue => {
                let _ = list_active_leases_blocking(
                    &self.gpu_lease_manager,
                    &self.store,
                    self.clock.now_epoch_ms(),
                )
                .await?;
                let promoted = self.promote_queue_once().await?;
                let running_leases = list_active_leases_blocking(
                    &self.gpu_lease_manager,
                    &self.store,
                    self.clock.now_epoch_ms(),
                )
                .await?;
                let remaining_queued = self.execution_core().list_unspawned_queued_records()?;
                let queued = build_queued_run_views(&self.store, &remaining_queued);
                let snapshot = QueueSnapshot {
                    running_leases,
                    queued,
                    promoted,
                };
                Ok((
                    ExpControlData {
                        action: ControlAction::Queue,
                        exp_id: input.exp_id,
                        previous_status: None,
                        current_status: None,
                        new_exp_id: None,
                        exit_code: None,
                        recovered_exp_ids: Vec::new(),
                        audit_summary: None,
                        summary: None,
                        artifact_delta: None,
                        guard_verdict: None,
                        queue: Some(snapshot),
                        gpu_lease: None,
                    },
                    false,
                ))
            }
        }
    }

    fn build_cancel_response(
        &self,
        exp_id: ExperimentId,
        previous_status: ExperimentStatus,
        current: ExperimentRecord,
        guard_verdict: Option<GuardVerdict>,
    ) -> Result<ExpControlData, CoreError> {
        let audit_summary = self.store.get_latest_audit(&exp_id)?;
        let attach_inline = current.status.is_terminal();
        let artifact_delta = if current.status.is_terminal() {
            self.artifact_delta_for(&exp_id)
        } else {
            None
        };
        let mut outer = ExpControlData {
            action: ControlAction::Cancel,
            exp_id: Some(exp_id.clone()),
            previous_status: Some(previous_status),
            current_status: Some(current.status),
            new_exp_id: None,
            exit_code: current.exit_code,
            recovered_exp_ids: Vec::new(),
            audit_summary: if attach_inline {
                cobudget_audit_summary_for_inline(audit_summary)
            } else {
                audit_summary
            },
            summary: None,
            artifact_delta,
            guard_verdict,
            queue: None,
            gpu_lease: None,
        };
        if attach_inline {
            let budget = compute_inline_summary_budget(&outer);
            outer.summary = self.build_inline_summary(&exp_id, Some(budget));
        }
        Ok(outer)
    }

    async fn cancel_experiment_inner(
        &self,
        exp_id: ExperimentId,
        reason: String,
    ) -> Result<ExpControlData, CoreError> {
        let existing = self
            .store
            .get_experiment(&exp_id)?
            .ok_or_else(|| CoreError::NotFound(format!("experiment not found: {exp_id}")))?;
        let previous_status = existing.status;
        if previous_status.is_terminal() {
            if let Some(guard_verdict) = self.guard_verdict_for(&exp_id) {
                return self.build_cancel_response(
                    exp_id,
                    previous_status,
                    existing,
                    Some(guard_verdict),
                );
            }
            return Err(CoreError::InvalidStateTransition {
                from: previous_status.to_string(),
                to: ExperimentStatus::Cancelled.to_string(),
                reason: "cannot cancel an experiment in a terminal state".to_owned(),
            });
        }

        let mut cancelled_queued_directly = false;
        let mut active_entry = {
            let guard = lock_unpoisoned(&self.active_tasks);
            guard.get(&exp_id).cloned()
        };

        if previous_status == ExperimentStatus::Queued && active_entry.is_none() {
            let _promote_guard = self.queue_promote_lock.lock().await;
            active_entry = {
                let guard = lock_unpoisoned(&self.active_tasks);
                guard.get(&exp_id).cloned()
            };
            if active_entry.is_none() {
                let latest = self.store.get_experiment(&exp_id)?.ok_or_else(|| {
                    CoreError::NotFound(format!("experiment not found: {exp_id}"))
                })?;
                if latest.status == ExperimentStatus::Queued {
                    let _ = self.store.transition_status(&StatusTransition {
                        exp_id: exp_id.clone(),
                        expected_from: ExperimentStatus::Queued,
                        to_status: ExperimentStatus::Cancelled,
                        reason: reason.clone(),
                        exit_code: latest.exit_code,
                        os_pid: latest.os_pid,
                        now_ms: self.clock.now_epoch_ms(),
                    })?;
                    {
                        let mut guard = lock_unpoisoned(&self.queued_capture_specs);
                        guard.remove(&exp_id);
                    }
                    self.queue_notify.notify_waiters();
                    cancelled_queued_directly = true;
                }
            }
        }

        if let Some(entry) = active_entry {
            entry.cancel_token.cancel();
            let _ = tokio::time::timeout(
                Duration::from_millis(CANCEL_WAIT_TIMEOUT_MS),
                wait_for_entry(&entry),
            )
            .await;
        }

        let mut current = self
            .store
            .get_experiment(&exp_id)?
            .ok_or_else(|| CoreError::NotFound(format!("experiment not found: {exp_id}")))?;
        if !cancelled_queued_directly && !current.status.is_terminal() {
            let transition = StatusTransition {
                exp_id: exp_id.clone(),
                expected_from: current.status,
                to_status: ExperimentStatus::Cancelled,
                reason,
                exit_code: current.exit_code,
                os_pid: current.os_pid,
                now_ms: self.clock.now_epoch_ms(),
            };
            match self.store.transition_status(&transition) {
                Ok(updated) => current = updated,
                Err(CoreError::InvalidStateTransition { .. }) => {
                    if let Some(reloaded) = self.store.get_experiment(&exp_id)? {
                        current = reloaded;
                    }
                }
                Err(err) => return Err(err),
            }
        }

        if current.status.is_terminal() {
            finalize_artifact_capture(
                &self.store,
                &self.config.workspace_root,
                &self.artifact_captures,
                &self.artifact_deltas,
                &exp_id,
                self.clock.now_epoch_ms(),
            )
            .await;
        }
        let guard_verdict = if current.status.is_terminal() {
            self.guard_verdict_for(&exp_id)
        } else {
            None
        };
        self.build_cancel_response(exp_id, previous_status, current, guard_verdict)
    }

    async fn retry_experiment_inner(
        &self,
        exp_id: ExperimentId,
        wait_secs: u64,
        rpc_started: Instant,
    ) -> Result<(ExpControlData, bool), CoreError> {
        let original = self
            .store
            .get_experiment(&exp_id)?
            .ok_or_else(|| CoreError::NotFound(format!("experiment not found: {exp_id}")))?;
        if !original.status.is_retryable() {
            return Err(CoreError::InvalidStateTransition {
                from: original.status.to_string(),
                to: ExperimentStatus::Queued.to_string(),
                reason: "only failed, cancelled, orphaned, or timed_out experiments can be retried"
                    .to_owned(),
            });
        }
        let original_gpu_policy = load_optional_gpu_policy(&self.store, &original.exp_id)?;
        let executor = self.executor_for_target(&original.target)?;
        let inherited_guard = match self.store.get_experiment_guard(&original.exp_id) {
            Ok(guard) => guard,
            Err(err) if is_unsupported_store_error(&err) => None,
            Err(err) => return Err(err),
        };
        let existing_audit = self.store.get_latest_audit(&original.exp_id)?;
        let should_reaudit = self.config.workspace.require_audit
            || existing_audit.as_ref().is_some_and(|summary| {
                matches!(
                    summary.verdict,
                    AuditVerdict::Fail | AuditVerdict::Unavailable
                )
            });
        let mut audit_rollback_sig: Option<(PathBuf, u64)> = None;
        let (audit_summary, mut degraded, blocked_by_audit_fail) = if should_reaudit {
            let evaluation = self
                .evaluate_pre_exec_audit_cached(&original.cwd_rel)
                .await?;
            let audit_dir = self.audit_target_dir(&original.cwd_rel);
            let outcome = evaluation.outcome;
            let (_, rollback_sig) = self.synchronize_emitted_audit_signature(
                &audit_dir,
                &outcome,
                evaluation.has_workspace_fingerprint,
                false,
            );
            audit_rollback_sig = rollback_sig;
            (
                Some(outcome.summary),
                outcome.degraded,
                outcome.blocked_by_audit_fail,
            )
        } else {
            (existing_audit, false, false)
        };

        let new_exp_id = match self.allocate_experiment_id() {
            Ok(new_exp_id) => new_exp_id,
            Err(err) => {
                self.rollback_emitted_audit_signature(audit_rollback_sig.as_ref());
                return Err(err);
            }
        };
        let admitting_guard =
            AdmittingGuard::new(Arc::clone(&self.admitting_experiments), new_exp_id.clone());
        let new_exp = NewExperiment {
            exp_id: new_exp_id,
            workspace_id: original.workspace_id.clone(),
            name: original.name.clone(),
            idempotency_key: None,
            command: original.command.clone(),
            cwd_rel: original.cwd_rel.clone(),
            env: original.env.clone(),
            target: original.target.clone(),
            timeout_secs: original.timeout_secs,
            attempt_number: original.attempt_number.saturating_add(1),
            parent_exp_id: Some(original.exp_id.clone()),
            created_at_ms: self.clock.now_epoch_ms(),
        };
        let created = match self.store.create_experiment(&new_exp) {
            Ok(created) => created,
            Err(err) => {
                self.rollback_emitted_audit_signature(audit_rollback_sig.as_ref());
                return Err(err);
            }
        };
        if let Some(ref policy) = original_gpu_policy
            && let Err(err) = persist_experiment_gpu_policy(&self.store, &created.exp_id, policy)
        {
            self.rollback_emitted_audit_signature(audit_rollback_sig.as_ref());
            return Err(err);
        }
        if let Some(ref summary) = audit_summary
            && let Err(err) =
                self.store
                    .record_audit(&created.exp_id, summary, self.clock.now_epoch_ms())
        {
            self.rollback_emitted_audit_signature(audit_rollback_sig.as_ref());
            return Err(err);
        }

        if let Some(ref guard) = inherited_guard
            && let Err(err) = self
                .store
                .set_experiment_guard(&created.exp_id, Some(guard))
            && !is_unsupported_store_error(&err)
        {
            self.rollback_emitted_audit_signature(audit_rollback_sig.as_ref());
            return Err(err);
        }

        self.capture_and_record_lineage(&created).await;

        if blocked_by_audit_fail {
            let failed_record = self.store.transition_status(&StatusTransition {
                exp_id: created.exp_id.clone(),
                expected_from: ExperimentStatus::Queued,
                to_status: ExperimentStatus::Failed,
                reason: "audit_failed".to_owned(),
                exit_code: None,
                os_pid: None,
                now_ms: self.clock.now_epoch_ms(),
            })?;
            return Ok((
                ExpControlData {
                    action: ControlAction::Retry,
                    exp_id: Some(original.exp_id),
                    previous_status: Some(original.status),
                    current_status: Some(failed_record.status),
                    new_exp_id: Some(failed_record.exp_id),
                    exit_code: None,
                    recovered_exp_ids: Vec::new(),
                    audit_summary,
                    summary: None,
                    artifact_delta: None,
                    guard_verdict: None,
                    queue: None,
                    gpu_lease: None,
                },
                true,
            ));
        }

        let mut initial_status = created.status;
        let mut initial_lease: Option<GpuLeaseView> = None;

        if matches!(created.target, ExecTargetSpec::Local)
            && let Some(policy) = original_gpu_policy
            && policy != GpuPolicy::None
        {
            match self
                .admit_local_gpu_experiment(
                    &created,
                    policy,
                    executor,
                    None,
                    inherited_guard,
                    admitting_guard,
                )
                .await?
            {
                LocalGpuAdmission::Started {
                    status,
                    lease,
                    degraded_gpu_reason,
                } => {
                    initial_status = status;
                    initial_lease = lease;
                    if degraded_gpu_reason.is_some() {
                        degraded = true;
                    }
                }
                LocalGpuAdmission::Queued { .. } => {
                    initial_status = ExperimentStatus::Queued;
                }
            }
        } else {
            self.prepare_artifact_capture(&created.exp_id, &created.command, &created.target, None)
                .await;
            self.spawn_experiment_task(created.clone(), executor, inherited_guard);
            admitting_guard.release();
        }

        if wait_secs == 0 {
            return Ok((
                ExpControlData {
                    action: ControlAction::Retry,
                    exp_id: Some(original.exp_id),
                    previous_status: Some(original.status),
                    current_status: Some(initial_status),
                    new_exp_id: Some(created.exp_id),
                    exit_code: None,
                    recovered_exp_ids: Vec::new(),
                    audit_summary,
                    summary: None,
                    artifact_delta: None,
                    guard_verdict: None,
                    queue: None,
                    gpu_lease: initial_lease,
                },
                degraded,
            ));
        }

        let wait_dur = remaining_safe_wait_duration(wait_secs, rpc_started.elapsed());
        let final_rec = self
            .wait_for_experiment_for_duration(&created.exp_id, wait_dur)
            .await?;
        let attach_inline = final_rec.status.is_terminal();
        let artifact_delta = if final_rec.status.is_terminal() {
            self.artifact_delta_for(&final_rec.exp_id)
        } else {
            None
        };
        let guard_verdict = if final_rec.status.is_terminal() {
            self.guard_verdict_for(&final_rec.exp_id)
        } else {
            None
        };
        let gpu_lease = if final_rec.status == ExperimentStatus::Running {
            initial_lease.or_else(|| self.execution_core().recorded_lease_for(&final_rec.exp_id))
        } else {
            None
        };
        let mut outer = ExpControlData {
            action: ControlAction::Retry,
            exp_id: Some(original.exp_id),
            previous_status: Some(original.status),
            current_status: Some(final_rec.status),
            new_exp_id: Some(final_rec.exp_id.clone()),
            exit_code: final_rec.exit_code,
            recovered_exp_ids: Vec::new(),
            audit_summary: if attach_inline {
                cobudget_audit_summary_for_inline(audit_summary)
            } else {
                audit_summary
            },
            summary: None,
            artifact_delta,
            guard_verdict,
            queue: None,
            gpu_lease,
        };
        if attach_inline {
            let budget = compute_inline_summary_budget(&outer);
            outer.summary = self.build_inline_summary(&final_rec.exp_id, Some(budget));
        }

        Ok((outer, degraded))
    }

    pub fn query_log_and_metrics(
        &self,
        request_id: RequestId,
        input: LogAndMetricsInput,
    ) -> ResponseEnvelope<LogAndMetricsData> {
        let mode = input.mode;
        match self.query_log_and_metrics_inner(input) {
            Ok(mut outcome) => {
                if mode == LogQueryMode::Compare {
                    maybe_persist_compare_overflow(
                        &self.config.workspace_root,
                        TOOL_LOG_AND_METRICS,
                        &request_id,
                        &mut outcome.data,
                    );
                }
                let mut envelope =
                    ResponseEnvelope::ok(TOOL_LOG_AND_METRICS, request_id, outcome.data);
                if let Some(meta) = outcome.page_meta {
                    envelope.truncation_meta = Some(meta);
                }
                if matches!(mode, LogQueryMode::Search | LogQueryMode::Tail) {
                    fit_paged_log_envelope_to_budget(
                        &mut envelope,
                        &outcome.fetched_chunks,
                        outcome.max_items,
                    );
                }
                envelope
            }
            Err(err) => {
                ResponseEnvelope::err(TOOL_LOG_AND_METRICS, request_id, err.to_structured())
            }
        }
    }

    pub fn query_log_and_metrics_json(
        &self,
        request_id: RequestId,
        input: LogAndMetricsInput,
    ) -> BoundedJson {
        self.query_log_and_metrics(request_id, input)
            .into_bounded_json()
    }

    fn query_log_and_metrics_inner(
        &self,
        input: LogAndMetricsInput,
    ) -> Result<LogQueryOutcome, CoreError> {
        self.query_log_and_metrics_with_budget(input, None)
    }

    fn query_log_and_metrics_with_budget(
        &self,
        input: LogAndMetricsInput,
        max_data_bytes: Option<usize>,
    ) -> Result<LogQueryOutcome, CoreError> {
        input.validate()?;
        if input.mode == LogQueryMode::Compare {
            let row_limit = match input.limit {
                Some(raw) => {
                    let bounded = validate_bounded_limit(
                        Some(raw),
                        DEFAULT_LOG_LIMIT,
                        MAX_LOG_LIMIT,
                        "limit",
                    )?;
                    Some(usize::try_from(bounded).unwrap_or(usize::MAX))
                }
                None => None,
            };
            let ctx = CompareExecutionContext {
                store: self.store.as_ref(),
                workspace_id: &self.config.workspace.workspace_id,
                workspace_root: &self.config.workspace_root,
                external_run_reader: self.external_run_reader.as_deref(),
            };
            let (compare_data, anomalies_detected) = build_compare_data(&ctx, &input, row_limit)?;
            return Ok(LogQueryOutcome {
                data: LogAndMetricsData {
                    exp_id: input.exp_id,
                    mode: input.mode,
                    compression: CompressionStats::from_totals(0, 0, false),
                    log_lines: Vec::new(),
                    metrics: Vec::new(),
                    anomalies_detected,
                    artifact_ref: None,
                    artifacts: Vec::new(),
                    compare: Some(compare_data),
                    guard_verdict: None,
                },
                page_meta: None,
                fetched_chunks: Vec::new(),
                max_items: row_limit.unwrap_or(usize::MAX),
            });
        }
        if self.store.get_experiment(&input.exp_id)?.is_none() {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {}",
                input.exp_id
            )));
        }
        let limit = validate_bounded_limit(input.limit, DEFAULT_LOG_LIMIT, MAX_LOG_LIMIT, "limit")?;
        let parsed_cursor = match input.cursor.as_deref() {
            Some(cursor) => Some(parse_log_cursor(cursor)?),
            None => None,
        };
        let (store_after_seq, extra_lookahead) = match parsed_cursor {
            None => (None, 1u32),
            Some(ParsedLogCursor::AfterSeq(seq)) => (Some(seq), 1u32),
            Some(ParsedLogCursor::AfterSeqChunk { seq, .. }) => (seq.checked_sub(1), 3u32),
        };
        let compression = self.store.log_compression_stats(&input.exp_id)?;

        if input.mode == LogQueryMode::Artifacts {
            let trimmed_query = input
                .query
                .as_deref()
                .map(str::trim)
                .filter(|query| !query.is_empty());
            let artifacts = match trimmed_query {
                Some(query) => {
                    let workspace_id = &self.config.workspace.workspace_id;
                    let max_scan =
                        u32::try_from(snapshot::MAX_PERSISTED_ARTIFACTS).unwrap_or(MAX_LOG_LIMIT);
                    let hits =
                        self.store
                            .search_run_artifacts_fts(workspace_id, query, max_scan)?;
                    let owned = self.store.list_run_artifacts(&input.exp_id, max_scan)?;
                    let limit_usize = usize::try_from(limit).unwrap_or(usize::MAX);
                    let mut seen = HashSet::new();
                    let mut filtered = Vec::new();
                    for hit in hits {
                        if !owned.iter().any(|candidate| candidate == &hit) {
                            continue;
                        }
                        if !seen.insert((hit.path_rel.clone(), hit.change_kind)) {
                            continue;
                        }
                        filtered.push(hit);
                        if filtered.len() >= limit_usize {
                            break;
                        }
                    }
                    filtered
                }
                None => self.store.list_run_artifacts(&input.exp_id, limit)?,
            };
            let rel = snapshot::snapshot_rel_path(&input.exp_id, SnapshotPhase::Post);
            let artifact_ref = if self.config.workspace_root.join(&rel).is_file() {
                ArtifactRef::new(&rel).ok()
            } else {
                None
            };
            let max_items = usize::try_from(limit).unwrap_or(usize::MAX);
            return Ok(LogQueryOutcome {
                data: LogAndMetricsData {
                    exp_id: input.exp_id,
                    mode: input.mode,
                    compression,
                    log_lines: Vec::new(),
                    metrics: Vec::new(),
                    anomalies_detected: 0,
                    artifact_ref,
                    artifacts,
                    compare: None,
                    guard_verdict: None,
                },
                page_meta: None,
                fetched_chunks: Vec::new(),
                max_items,
            });
        }

        if input.mode == LogQueryMode::Summary {
            let chunk_scan_limit = limit.max(SUMMARY_CHUNK_SCAN_MIN_LIMIT);
            let scan_limit_usize = usize::try_from(chunk_scan_limit).unwrap_or(usize::MAX);
            let tail_chunks = self.store.list_log_chunks(
                &input.exp_id,
                input.stream,
                store_after_seq,
                chunk_scan_limit,
                true,
            )?;
            let tail_saturated = tail_chunks.len() >= scan_limit_usize;
            let (mut chunks, stderr_saturated) = if input.stream.is_none() {
                let stderr_chunks = self.store.list_log_chunks(
                    &input.exp_id,
                    Some(LogStream::Stderr),
                    store_after_seq,
                    chunk_scan_limit,
                    true,
                )?;
                let stderr_sat = stderr_chunks.len() >= scan_limit_usize;
                (merge_summary_chunks(tail_chunks, stderr_chunks), stderr_sat)
            } else {
                (tail_chunks, false)
            };
            if let Some(ParsedLogCursor::AfterSeqChunk { seq, chunk_id }) = parsed_cursor {
                chunks.retain(|chunk| (chunk.seq, chunk.chunk_id) > (seq, chunk_id));
            }
            if compression.has_fatal_trace
                && (tail_saturated || stderr_saturated)
                && !chunks.iter().any(|chunk| chunk.has_fatal_trace)
            {
                let recovered = self.recover_earlier_fatal_chunks(
                    &input.exp_id,
                    input.stream,
                    store_after_seq,
                    &chunks,
                    stderr_saturated,
                )?;
                if !recovered.is_empty() {
                    chunks = merge_summary_chunks(chunks, recovered);
                    if let Some(ParsedLogCursor::AfterSeqChunk { seq, chunk_id }) = parsed_cursor {
                        chunks.retain(|chunk| (chunk.seq, chunk.chunk_id) > (seq, chunk_id));
                    }
                }
            }
            let metric_records = self.store.query_metrics(&MetricQuery {
                exp_id: input.exp_id.clone(),
                names: input.metric_names.clone(),
                limit: SUMMARY_METRIC_SCAN_LIMIT,
            })?;
            let artifact_ref = chunks
                .iter()
                .find_map(|chunk| chunk.artifact_ref.clone())
                .or_else(|| {
                    self.store
                        .list_log_chunks(&input.exp_id, None, None, 1, true)
                        .ok()
                        .and_then(|list| list.into_iter().find_map(|chunk| chunk.artifact_ref))
                });
            let max_items = usize::try_from(limit).unwrap_or(usize::MAX);
            let guard_verdict = self.guard_verdict_for(&input.exp_id);
            let assembled = assemble_summary(SummaryAssemblyInput {
                exp_id: &input.exp_id,
                compression: &compression,
                chunks: &chunks,
                metric_records: &metric_records,
                artifact_ref: artifact_ref.as_ref(),
                guard_verdict: guard_verdict.as_ref(),
                line_limit: max_items,
                metric_limit: max_items,
                max_data_bytes,
            });
            return Ok(LogQueryOutcome {
                data: LogAndMetricsData {
                    exp_id: input.exp_id,
                    mode: input.mode,
                    compression,
                    log_lines: assembled.log_lines,
                    metrics: assembled.metrics,
                    anomalies_detected: assembled.anomalies_detected,
                    artifact_ref,
                    artifacts: Vec::new(),
                    compare: None,
                    guard_verdict,
                },
                page_meta: None,
                fetched_chunks: Vec::new(),
                max_items,
            });
        }

        let (fetched_chunks, metric_records) = match input.mode {
            LogQueryMode::Summary | LogQueryMode::Artifacts | LogQueryMode::Compare => {
                (Vec::new(), Vec::new())
            }
            LogQueryMode::Search => {
                let query = input
                    .query
                    .as_deref()
                    .map(str::trim)
                    .filter(|q| !q.is_empty())
                    .ok_or_else(|| {
                        CoreError::InvalidInput("query is required for search mode".to_owned())
                    })?;
                let mut chunks = self.store.search_logs_fts(
                    &input.exp_id,
                    query,
                    input.stream,
                    store_after_seq,
                    limit.saturating_add(extra_lookahead),
                )?;
                if let Some(ParsedLogCursor::AfterSeqChunk { seq, chunk_id }) = parsed_cursor {
                    chunks.retain(|chunk| (chunk.seq, chunk.chunk_id) > (seq, chunk_id));
                }
                (chunks, Vec::new())
            }
            LogQueryMode::Tail => {
                let tail = parsed_cursor.is_none();
                let fetch_limit = if tail {
                    limit
                } else {
                    limit.saturating_add(extra_lookahead)
                };
                let mut chunks = self.store.list_log_chunks(
                    &input.exp_id,
                    input.stream,
                    store_after_seq,
                    fetch_limit,
                    tail,
                )?;
                if let Some(ParsedLogCursor::AfterSeqChunk { seq, chunk_id }) = parsed_cursor {
                    chunks.retain(|chunk| (chunk.seq, chunk.chunk_id) > (seq, chunk_id));
                }
                (chunks, Vec::new())
            }
            LogQueryMode::Metrics => {
                let metrics = self.store.query_metrics(&MetricQuery {
                    exp_id: input.exp_id.clone(),
                    names: input.metric_names.clone(),
                    limit,
                })?;
                (Vec::new(), metrics)
            }
        };

        let artifact_ref = fetched_chunks
            .iter()
            .find_map(|chunk| chunk.artifact_ref.clone())
            .or_else(|| {
                self.store
                    .list_log_chunks(&input.exp_id, None, None, 1, true)
                    .ok()
                    .and_then(|list| list.into_iter().find_map(|chunk| chunk.artifact_ref))
            });

        let max_items = usize::try_from(limit).unwrap_or(usize::MAX);
        let page_chunks = &fetched_chunks[..fetched_chunks.len().min(max_items)];
        let log_lines = match input.mode {
            LogQueryMode::Search => {
                let query = input.query.as_deref().unwrap_or("");
                chunks_to_matching_line_views(page_chunks, query, max_items, MAX_LINE_VIEW_BYTES)
            }
            _ => chunks_to_line_views(page_chunks, max_items),
        };
        let page_meta = match input.mode {
            LogQueryMode::Search | LogQueryMode::Tail => {
                let last_emitted_idx = last_emitted_chunk_index(page_chunks, &log_lines);
                last_emitted_idx.and_then(|idx| {
                    let last_chunk = fetched_chunks.get(idx)?;
                    let next_remaining = fetched_chunks.get(idx + 1..)?;
                    let first_remaining = next_remaining.first()?;
                    let next_shares_seq = first_remaining.seq == last_chunk.seq;
                    Some(TruncationMeta {
                        total_bytes: 0,
                        omitted_items: next_remaining.len(),
                        next_cursor: Some(encode_chunk_cursor(
                            last_chunk.seq,
                            last_chunk.chunk_id,
                            next_shares_seq,
                        )),
                        artifact_ref: artifact_ref.clone(),
                    })
                })
            }
            LogQueryMode::Summary
            | LogQueryMode::Metrics
            | LogQueryMode::Artifacts
            | LogQueryMode::Compare => None,
        };
        let metrics: Vec<MetricPointView> = metric_records
            .into_iter()
            .map(|record| MetricPointView {
                name: record.name,
                step: record.step,
                epoch: record.epoch,
                value_f64: record.value_f64,
                special_value: record.special_value,
                unit: record.unit,
                is_anomaly: record.is_anomaly,
            })
            .collect();

        let anomalies_detected = match input.mode {
            LogQueryMode::Summary
            | LogQueryMode::Metrics
            | LogQueryMode::Artifacts
            | LogQueryMode::Compare => metrics.iter().filter(|m| m.is_anomaly).count(),
            LogQueryMode::Search | LogQueryMode::Tail => self
                .store
                .query_metrics(&MetricQuery {
                    exp_id: input.exp_id.clone(),
                    names: None,
                    limit: MAX_LOG_LIMIT,
                })?
                .into_iter()
                .filter(|m| m.is_anomaly)
                .count(),
        };

        Ok(LogQueryOutcome {
            data: LogAndMetricsData {
                exp_id: input.exp_id,
                mode: input.mode,
                compression,
                log_lines,
                metrics,
                anomalies_detected,
                artifact_ref,
                artifacts: Vec::new(),
                compare: None,
                guard_verdict: None,
            },
            page_meta,
            fetched_chunks,
            max_items,
        })
    }

    fn recover_earlier_fatal_chunks(
        &self,
        exp_id: &ExperimentId,
        stream: Option<LogStream>,
        after_seq: Option<u64>,
        loaded_chunks: &[LogChunkRecord],
        stderr_saturated: bool,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        let mut recovered: Vec<LogChunkRecord> = Vec::new();
        let mut scanned = 0usize;

        match stream {
            Some(target_stream) => {
                let earliest_seq = loaded_chunks
                    .iter()
                    .filter(|chunk| chunk.stream == target_stream)
                    .map(|chunk| chunk.seq)
                    .min();
                let stream_fatals = self.recover_stream_fatal_chunks(
                    exp_id,
                    target_stream,
                    after_seq,
                    earliest_seq,
                    &mut scanned,
                )?;
                recovered.extend(stream_fatals);
            }
            None => {
                if stderr_saturated {
                    let earliest_stderr_seq = loaded_chunks
                        .iter()
                        .filter(|chunk| chunk.stream == LogStream::Stderr)
                        .map(|chunk| chunk.seq)
                        .min();
                    let stderr_fatals = self.recover_stream_fatal_chunks(
                        exp_id,
                        LogStream::Stderr,
                        after_seq,
                        earliest_stderr_seq,
                        &mut scanned,
                    )?;
                    recovered.extend(stderr_fatals);
                }
                let earliest_stdout_seq = loaded_chunks
                    .iter()
                    .filter(|chunk| chunk.stream == LogStream::Stdout)
                    .map(|chunk| chunk.seq)
                    .min();
                let stdout_fatals = self.recover_stream_fatal_chunks(
                    exp_id,
                    LogStream::Stdout,
                    after_seq,
                    earliest_stdout_seq,
                    &mut scanned,
                )?;
                recovered.extend(stdout_fatals);
            }
        }

        recovered.sort_by_key(|chunk| (chunk.seq, chunk.chunk_id));
        if recovered.len() > MAX_RECOVERED_FATAL_CHUNKS {
            let drain_count = recovered.len() - MAX_RECOVERED_FATAL_CHUNKS;
            recovered.drain(..drain_count);
        }
        Ok(recovered)
    }

    fn recover_stream_fatal_chunks(
        &self,
        exp_id: &ExperimentId,
        stream: LogStream,
        after_seq: Option<u64>,
        earliest_loaded_seq: Option<u64>,
        scanned: &mut usize,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        let mut recovered: VecDeque<LogChunkRecord> =
            VecDeque::with_capacity(MAX_RECOVERED_FATAL_CHUNKS);
        let mut page_after_seq = after_seq;

        while *scanned < MAX_FATAL_RECOVERY_CHUNKS {
            let remaining = MAX_FATAL_RECOVERY_CHUNKS.saturating_sub(*scanned);
            let page_limit = u32::try_from(remaining)
                .unwrap_or(FATAL_RECOVERY_PAGE_SIZE)
                .min(FATAL_RECOVERY_PAGE_SIZE);
            if page_limit == 0 {
                break;
            }
            let page = self.store.list_log_chunks(
                exp_id,
                Some(stream),
                page_after_seq,
                page_limit,
                false,
            )?;
            if page.is_empty() {
                break;
            }
            let page_len = page.len();
            let mut reached_loaded = false;
            let mut last_seq = None;

            for chunk in page {
                *scanned = scanned.saturating_add(1);
                last_seq = Some(chunk.seq);
                if earliest_loaded_seq.is_some_and(|bound| chunk.seq >= bound) {
                    reached_loaded = true;
                    break;
                }
                if chunk.has_fatal_trace {
                    if recovered.len() >= MAX_RECOVERED_FATAL_CHUNKS {
                        recovered.pop_front();
                    }
                    recovered.push_back(chunk);
                }
            }

            if reached_loaded || page_len < usize::try_from(page_limit).unwrap_or(usize::MAX) {
                break;
            }
            let Some(next_after) = last_seq else {
                break;
            };
            if page_after_seq.is_some_and(|prev| next_after <= prev) {
                break;
            }
            page_after_seq = Some(next_after);
        }

        Ok(recovered.into_iter().collect())
    }

    fn spawn_experiment_task(
        &self,
        record: ExperimentRecord,
        executor: Arc<dyn CommandExecutor>,
        guard: Option<EarlyStopGuard>,
    ) {
        let spawn_env = record.env.clone();
        self.execution_core()
            .spawn_experiment_task_inner(SpawnTaskParams {
                record,
                executor,
                spawn_env,
                already_running: false,
                gpu_lease: None,
                pending_capture_spec: None,
                guard,
            });
    }

    fn executor_for_target(
        &self,
        target: &ExecTargetSpec,
    ) -> Result<Arc<dyn CommandExecutor>, CoreError> {
        let kind = target.kind();
        self.executors.get(&kind).cloned().ok_or_else(|| {
            CoreError::InvalidInput(format!("no command executor registered for target: {kind}"))
        })
    }

    fn allocate_experiment_id(&self) -> Result<ExperimentId, CoreError> {
        let now_ms = self.clock.now_epoch_ms().max(0);
        for _ in 0..MAX_ID_ALLOCATION_ATTEMPTS {
            let seq = self.id_counter.fetch_add(1, Ordering::Relaxed);
            let candidate = ExperimentId::new(format!("exp_{now_ms}_{seq}"))?;
            if self.store.get_experiment(&candidate)?.is_none() {
                return Ok(candidate);
            }
        }
        Err(CoreError::InternalError(
            "failed to allocate unique experiment id".to_owned(),
        ))
    }

    fn elapsed_since(&self, started_ms: i64, fallback_ms: u64) -> u64 {
        let delta = self.clock.now_epoch_ms().saturating_sub(started_ms);
        if delta > 0 {
            u64::try_from(delta).unwrap_or(fallback_ms)
        } else {
            fallback_ms
        }
    }
}

fn load_optional_experiment_guard(
    store: &Arc<dyn ExperimentStore>,
    exp_id: &ExperimentId,
) -> Result<Option<EarlyStopGuard>, CoreError> {
    match store.get_experiment_guard(exp_id) {
        Ok(guard) => Ok(guard),
        Err(err) if is_unsupported_store_error(&err) => Ok(None),
        Err(err) => Err(err),
    }
}

async fn prepare_artifact_capture_into(
    workspace_root: &Path,
    artifact_captures: &Arc<Mutex<HashMap<ExperimentId, PendingArtifactCapture>>>,
    exp_id: &ExperimentId,
    command: &[String],
    target: &ExecTargetSpec,
    requested: Option<&CaptureArtifactsSpec>,
) {
    let Some(spec) = WorkerRuntime::resolve_capture_spec(target, command, requested) else {
        return;
    };
    let root = workspace_root.to_path_buf();
    let exp_for_task = exp_id.clone();
    let spec_for_task = spec.clone();
    let pre = match tokio::task::spawn_blocking(move || {
        let pre = snapshot::walk_workspace(&root, &spec_for_task);
        let _ = snapshot::persist_snapshot(&root, &exp_for_task, SnapshotPhase::Pre, &pre);
        pre
    })
    .await
    {
        Ok(pre) => pre,
        Err(_) => return,
    };
    let mut guard = lock_unpoisoned(artifact_captures);
    guard.insert(exp_id.clone(), PendingArtifactCapture { spec, pre });
}

async fn finalize_artifact_capture(
    store: &Arc<dyn ExperimentStore>,
    workspace_root: &Path,
    artifact_captures: &Arc<Mutex<HashMap<ExperimentId, PendingArtifactCapture>>>,
    artifact_deltas: &Arc<Mutex<ArtifactDeltaCache>>,
    exp_id: &ExperimentId,
    now_ms: i64,
) {
    let pending = {
        let mut guard = lock_unpoisoned(artifact_captures);
        guard.remove(exp_id)
    };
    let Some(pending) = pending else {
        return;
    };
    let store_for_task = Arc::clone(store);
    let root = workspace_root.to_path_buf();
    let exp_for_task = exp_id.clone();
    let delta = match tokio::task::spawn_blocking(move || {
        let post = snapshot::walk_workspace(&root, &pending.spec);
        let _ = snapshot::persist_snapshot(&root, &exp_for_task, SnapshotPhase::Post, &post);
        let inline_limit = snapshot::inline_delta_limit(&pending.spec);
        let computed = snapshot::compute_artifact_delta(
            &root,
            &exp_for_task,
            &pending.pre,
            &post,
            inline_limit,
        );
        if !computed.persisted_entries.is_empty() {
            let _ = store_for_task.record_run_artifacts(
                &exp_for_task,
                &computed.persisted_entries,
                now_ms,
            );
        }
        computed.delta
    })
    .await
    {
        Ok(delta) => delta,
        Err(_) => return,
    };
    if delta.entries.is_empty() && !delta.walk_truncated && delta.omitted_entries == 0 {
        return;
    }
    let mut guard = lock_unpoisoned(artifact_deltas);
    guard.insert(exp_id.clone(), delta);
}

struct LogQueryOutcome {
    data: LogAndMetricsData,
    page_meta: Option<TruncationMeta>,
    fetched_chunks: Vec<LogChunkRecord>,
    max_items: usize,
}

fn last_emitted_chunk_index(
    page_chunks: &[LogChunkRecord],
    log_lines: &[LogLineView],
) -> Option<usize> {
    page_chunks
        .iter()
        .enumerate()
        .rev()
        .find(|(_, chunk)| {
            log_lines
                .iter()
                .any(|line| line.seq == chunk.seq && line.stream == chunk.stream)
        })
        .map(|(idx, _)| idx)
        .or_else(|| page_chunks.len().checked_sub(1))
}

fn build_paged_truncation_meta(
    fetched_chunks: &[LogChunkRecord],
    retained_end: Option<usize>,
    total_bytes: usize,
    omitted_items: usize,
    artifact_ref: &Option<ArtifactRef>,
    last_popped_seq: Option<u64>,
) -> TruncationMeta {
    let next_cursor = match retained_end.and_then(|idx| fetched_chunks.get(idx).map(|c| (idx, c))) {
        Some((idx, last_chunk)) => {
            let next_shares_seq = fetched_chunks
                .get(idx + 1)
                .is_some_and(|next| next.seq == last_chunk.seq);
            Some(encode_chunk_cursor(
                last_chunk.seq,
                last_chunk.chunk_id,
                next_shares_seq,
            ))
        }
        None => last_popped_seq.map(encode_seq_cursor),
    };
    TruncationMeta {
        total_bytes,
        omitted_items,
        next_cursor,
        artifact_ref: artifact_ref.clone(),
    }
}

fn fit_paged_log_envelope_to_budget(
    envelope: &mut ResponseEnvelope<LogAndMetricsData>,
    fetched_chunks: &[LogChunkRecord],
    max_items: usize,
) {
    let initial_bytes = match serde_json::to_vec(envelope) {
        Ok(bytes) => bytes.len(),
        Err(_) => return,
    };
    if initial_bytes <= MAX_ENVELOPE_BYTES {
        return;
    }

    let page_chunks = &fetched_chunks[..fetched_chunks.len().min(max_items)];
    let artifact_ref = envelope
        .truncation_meta
        .as_ref()
        .and_then(|meta| meta.artifact_ref.clone())
        .or_else(|| {
            envelope
                .data
                .as_ref()
                .and_then(|data| data.artifact_ref.clone())
        });
    let initial_omitted = envelope
        .truncation_meta
        .as_ref()
        .map_or(0, |meta| meta.omitted_items);

    let mut retained_end = envelope
        .data
        .as_ref()
        .and_then(|data| last_emitted_chunk_index(page_chunks, &data.log_lines));
    let mut dropped_lines = 0usize;
    let mut dropped_metrics = 0usize;
    let mut last_popped_seq: Option<u64> = None;

    for _ in 0..4096 {
        let mut progressed = false;
        if let Some(data) = envelope.data.as_mut() {
            if let Some(end_idx) = retained_end
                && end_idx > 0
                && let Some(end_chunk) = page_chunks.get(end_idx)
                && page_chunks[..end_idx].iter().any(|chunk| {
                    data.log_lines
                        .iter()
                        .any(|line| line.seq == chunk.seq && line.stream == chunk.stream)
                })
            {
                let target_seq = end_chunk.seq;
                let target_stream = end_chunk.stream;
                let before_len = data.log_lines.len();
                data.log_lines
                    .retain(|line| !(line.seq == target_seq && line.stream == target_stream));
                let removed = before_len.saturating_sub(data.log_lines.len());
                dropped_lines = dropped_lines.saturating_add(removed);
                if removed > 0 {
                    last_popped_seq = Some(target_seq);
                }
                retained_end = last_emitted_chunk_index(&page_chunks[..end_idx], &data.log_lines);
                progressed = true;
            } else if data.log_lines.len() > 1 {
                if let Some(removed) = data.log_lines.pop() {
                    dropped_lines = dropped_lines.saturating_add(1);
                    last_popped_seq = Some(removed.seq);
                    progressed = true;
                }
            } else if data.metrics.pop().is_some() {
                dropped_metrics = dropped_metrics.saturating_add(1);
                progressed = true;
            } else if let Some(removed) = data.log_lines.pop() {
                dropped_lines = dropped_lines.saturating_add(1);
                last_popped_seq = Some(removed.seq);
                progressed = true;
            }
        }

        if !progressed {
            break;
        }

        let remaining_chunks_len =
            retained_end.map_or(0, |idx| fetched_chunks.len().saturating_sub(idx + 1));
        let omitted_items = dropped_lines
            .saturating_add(dropped_metrics)
            .saturating_add(initial_omitted)
            .max(remaining_chunks_len)
            .max(1);

        envelope.truncated = true;
        envelope.truncation_meta = Some(build_paged_truncation_meta(
            fetched_chunks,
            retained_end,
            initial_bytes,
            omitted_items,
            &artifact_ref,
            last_popped_seq,
        ));

        if let Ok(candidate) = serde_json::to_vec(envelope)
            && candidate.len() <= MAX_ENVELOPE_BYTES
        {
            return;
        }
    }
}

fn cobudget_audit_summary_for_inline(audit: Option<AuditSummary>) -> Option<AuditSummary> {
    let mut summary = audit?;
    while summary.findings.len() > 1
        && serde_json::to_string(&summary).map_or(usize::MAX, |s| s.len())
            > MAX_INLINE_COBUDGET_AUDIT_BYTES
    {
        summary.findings.pop();
    }
    Some(summary)
}

fn compute_inline_summary_budget<T: serde::Serialize>(outer_without_summary: &T) -> usize {
    let outer_bytes =
        serde_json::to_string(outer_without_summary).map_or(MAX_ENVELOPE_BYTES, |s| s.len());
    MAX_ENVELOPE_BYTES.saturating_sub(
        SUMMARY_ENVELOPE_FRAME_RESERVE_BYTES + INLINE_SUMMARY_EXTRA_MARGIN_BYTES + outer_bytes,
    )
}

pub(crate) fn describe_silent_exit_hint(code: Option<i32>) -> Option<&'static str> {
    match code {
        Some(137) => Some("SIGKILL / likely OOM killer"),
        Some(139) => Some("SIGSEGV / segmentation fault"),
        Some(134) => Some("SIGABRT"),
        Some(136) => Some("SIGFPE"),
        Some(143) => Some("SIGTERM"),
        Some(-1073741819) => Some("STATUS_ACCESS_VIOLATION"),
        Some(-1073741571) => Some("STATUS_STACK_OVERFLOW"),
        Some(-1073740791) => Some("STATUS_STACK_BUFFER_OVERRUN"),
        _ => None,
    }
}

pub(crate) fn remaining_safe_wait_duration(wait_secs: u64, elapsed: Duration) -> Duration {
    let target_ms = wait_secs.min(SAFE_RPC_WAIT_SECS).saturating_mul(1_000);
    let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    Duration::from_millis(target_ms.saturating_sub(elapsed_ms))
}

fn submit_next_hint(base: &str, audit_unchanged: bool) -> String {
    if audit_unchanged {
        format!("{base}; audit unchanged")
    } else {
        base.to_owned()
    }
}

fn command_basename(program: &str) -> String {
    let trimmed = program.trim().trim_matches('"');
    let basename = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    let lower = basename.to_ascii_lowercase();
    match lower.strip_suffix(".exe") {
        Some(stripped) => stripped.to_owned(),
        None => lower,
    }
}

fn is_python_program(name: &str) -> bool {
    if matches!(name, "python" | "python3" | "py") {
        return true;
    }
    name.strip_prefix("python3.").is_some_and(|suffix| {
        !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit())
    })
}

fn python_has_inline_code_flag(args: &[String]) -> bool {
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        let arg = arg.as_str();
        if arg == "--" || arg == "-m" {
            return false;
        }
        if arg == "-c" {
            return true;
        }
        if !arg.starts_with('-') {
            return false;
        }
        if matches!(arg, "-W" | "-X" | "-Q" | "--check-hash-based-pycs") {
            idx = idx.saturating_add(2);
            continue;
        }
        idx = idx.saturating_add(1);
    }
    false
}

fn node_has_eval_flag(args: &[String]) -> bool {
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        let arg = arg.as_str();
        if arg == "--" {
            return false;
        }
        if matches!(arg, "-e" | "--eval" | "-p" | "--print")
            || arg.starts_with("--eval=")
            || arg.starts_with("--print=")
        {
            return true;
        }
        if !arg.starts_with('-') {
            return false;
        }
        if matches!(
            arg,
            "-r" | "--require"
                | "--import"
                | "--loader"
                | "--experimental-loader"
                | "--conditions"
                | "-C"
                | "--input-type"
        ) {
            idx = idx.saturating_add(2);
            continue;
        }
        idx = idx.saturating_add(1);
    }
    false
}

fn is_posix_combined_shell_flag(arg: &str) -> bool {
    if arg.starts_with("--") {
        return false;
    }
    let Some(flags) = arg.strip_prefix('-') else {
        return false;
    };
    const POSIX_SHORT_FLAGS: &[u8] = b"abefhklmnprstuvxBCEHPTc";
    !flags.is_empty()
        && flags.bytes().all(|byte| POSIX_SHORT_FLAGS.contains(&byte))
        && flags.bytes().any(|byte| byte == b'c')
}

fn posix_shell_has_inline_flag(args: &[String]) -> bool {
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        let arg = arg.as_str();
        if arg == "--" {
            return false;
        }
        if matches!(arg, "-o" | "+o") {
            idx = idx.saturating_add(2);
            continue;
        }
        if is_posix_combined_shell_flag(arg) {
            return true;
        }
        if !arg.starts_with('-') && !arg.starts_with('+') {
            return false;
        }
        idx = idx.saturating_add(1);
    }
    false
}

fn powershell_has_inline_flag(args: &[String]) -> bool {
    const VALUE_OPTIONS: &[&str] = &[
        "-executionpolicy",
        "-outputformat",
        "-inputformat",
        "-workingdirectory",
        "-windowstyle",
        "-configurationname",
        "-custompipename",
        "-settingsfile",
    ];
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        let arg = arg.as_str();
        if arg == "--" {
            return false;
        }
        let lower = arg.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "-c" | "-command" | "-encodedcommand" | "-enc"
        ) {
            return true;
        }
        if lower == "-file" {
            return false;
        }
        if VALUE_OPTIONS.contains(&lower.as_str()) {
            idx = idx.saturating_add(2);
            continue;
        }
        if !arg.starts_with('-') {
            return false;
        }
        idx = idx.saturating_add(1);
    }
    false
}

fn cmd_has_inline_flag(args: &[String]) -> bool {
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        let arg = arg.as_str();
        if arg.eq_ignore_ascii_case("/c") {
            return true;
        }
        let Some(rest) = arg.strip_prefix('/') else {
            return false;
        };
        let Some(first) = rest.chars().next() else {
            return false;
        };
        if !first.is_ascii_alphabetic() {
            return false;
        }
        idx = idx.saturating_add(1);
    }
    false
}

pub(crate) fn is_inline_probe_command(command: &[String]) -> bool {
    let Some((program, args)) = command.split_first() else {
        return false;
    };
    let name = command_basename(program);
    if is_python_program(&name) {
        return python_has_inline_code_flag(args);
    }
    match name.as_str() {
        "node" => node_has_eval_flag(args),
        "bash" | "sh" => posix_shell_has_inline_flag(args),
        "pwsh" | "powershell" => powershell_has_inline_flag(args),
        "cmd" => cmd_has_inline_flag(args),
        _ => false,
    }
}

fn is_excluded_fingerprint_dir(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    FINGERPRINT_EXCLUDED_DIRS
        .iter()
        .any(|excluded| *excluded == lower)
        || lower.starts_with("out-")
}

fn is_fingerprint_source_file(file_name: &str) -> bool {
    if let Some((_, extension)) = file_name.rsplit_once('.')
        && (extension.eq_ignore_ascii_case("py") || extension.eq_ignore_ascii_case("ipynb"))
    {
        return true;
    }
    if FINGERPRINT_EXACT_FILES.contains(&file_name) {
        return true;
    }
    file_name.starts_with("requirements") && file_name.ends_with(".txt")
}

fn fnv1a64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

const FNV1A64_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const AUDIT_SIGNATURE_FIELD_DELIMITER: u8 = 0xff;

fn audit_severity_tag(severity: AuditSeverity) -> &'static str {
    match severity {
        AuditSeverity::Info => "info",
        AuditSeverity::Warning => "warning",
        AuditSeverity::Critical => "critical",
    }
}

fn hash_audit_signature_field(hash: u64, bytes: &[u8]) -> u64 {
    let length = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let hash = fnv1a64_update(hash, &length.to_le_bytes());
    let hash = fnv1a64_update(hash, bytes);
    fnv1a64_update(hash, &[AUDIT_SIGNATURE_FIELD_DELIMITER])
}

pub(crate) fn audit_findings_signature(summary: &AuditSummary) -> u64 {
    let mut findings: Vec<(&str, &str, &str)> = summary
        .findings
        .iter()
        .map(|finding| {
            (
                finding.rule_id.as_str(),
                audit_severity_tag(finding.severity),
                finding.summary.as_str(),
            )
        })
        .collect();
    findings.sort_unstable();
    let mut hash = FNV1A64_OFFSET_BASIS;
    hash = hash_audit_signature_field(hash, summary.verdict.as_str().as_bytes());
    hash = hash_audit_signature_field(hash, &summary.findings_total.to_le_bytes());
    match summary.degraded_reason.as_deref() {
        Some(reason) => {
            hash = hash_audit_signature_field(hash, &[1]);
            hash = hash_audit_signature_field(hash, reason.as_bytes());
        }
        None => {
            hash = hash_audit_signature_field(hash, &[0]);
        }
    }
    let finding_count = u64::try_from(findings.len()).unwrap_or(u64::MAX);
    hash = hash_audit_signature_field(hash, &finding_count.to_le_bytes());
    for (rule_id, severity_tag, finding_summary) in findings {
        hash = hash_audit_signature_field(hash, rule_id.as_bytes());
        hash = hash_audit_signature_field(hash, severity_tag.as_bytes());
        hash = hash_audit_signature_field(hash, finding_summary.as_bytes());
    }
    hash
}

pub(crate) fn compute_workspace_source_fingerprint(root: &Path) -> Option<(u64, usize)> {
    let mut entries: Vec<(String, u64, u128)> = Vec::new();
    let mut stack: Vec<(PathBuf, String, usize)> = vec![(root.to_path_buf(), String::new(), 0)];
    while let Some((dir, rel_prefix, depth)) = stack.pop() {
        let read_dir = match std::fs::read_dir(&dir) {
            Ok(read_dir) => read_dir,
            Err(_) => return None,
        };
        let mut children: Vec<(String, PathBuf, std::fs::FileType)> = Vec::new();
        for entry_result in read_dir {
            let entry = match entry_result {
                Ok(entry) => entry,
                Err(_) => return None,
            };
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(_) => return None,
            };
            let path = entry.path();
            let file_name = match entry.file_name().into_string() {
                Ok(name) => name,
                Err(_) => return None,
            };
            if file_type.is_symlink() {
                let target_metadata = std::fs::metadata(&path).ok()?;
                if target_metadata.is_dir() {
                    if !is_excluded_fingerprint_dir(&file_name) {
                        return None;
                    }
                } else if target_metadata.is_file() {
                    let link_target = std::fs::read_link(&path).ok()?;
                    let link_target_name =
                        link_target.file_name().and_then(|name| name.to_str())?;
                    let link_target_is_source = is_fingerprint_source_file(link_target_name);
                    if is_fingerprint_source_file(&file_name) || link_target_is_source {
                        return None;
                    }
                } else {
                    return None;
                }
                continue;
            }
            children.push((file_name, path, file_type));
        }
        children.sort_by(|left, right| left.0.cmp(&right.0));
        let mut child_dirs: Vec<(PathBuf, String, usize)> = Vec::new();
        for (file_name, path, file_type) in children {
            let rel = if rel_prefix.is_empty() {
                file_name.clone()
            } else {
                format!("{rel_prefix}/{file_name}")
            };
            if file_type.is_dir() {
                if is_excluded_fingerprint_dir(&file_name) {
                    continue;
                }
                if depth >= MAX_FINGERPRINT_DEPTH {
                    return None;
                }
                child_dirs.push((path, rel, depth + 1));
            } else if file_type.is_file() && is_fingerprint_source_file(&file_name) {
                let metadata = match std::fs::symlink_metadata(&path) {
                    Ok(metadata) => metadata,
                    Err(_) => return None,
                };
                if !metadata.is_file() {
                    return None;
                }
                let byte_len = metadata.len();
                let mtime_nanos = match metadata.modified() {
                    Ok(modified) => match modified.duration_since(std::time::UNIX_EPOCH) {
                        Ok(duration) => duration.as_nanos(),
                        Err(_) => return None,
                    },
                    Err(_) => return None,
                };
                entries.push((rel, byte_len, mtime_nanos));
                if entries.len() >= MAX_FINGERPRINT_FILES {
                    return None;
                }
            }
        }
        for child in child_dirs.into_iter().rev() {
            stack.push(child);
        }
    }
    if entries.is_empty() {
        return None;
    }
    entries.sort_by(|left, right| left.0.cmp(&right.0));
    let mut hash = 0xcbf29ce484222325u64;
    for (path, byte_len, mtime_nanos) in &entries {
        hash = fnv1a64_update(hash, path.as_bytes());
        hash = fnv1a64_update(hash, &byte_len.to_le_bytes());
        hash = fnv1a64_update(hash, &mtime_nanos.to_le_bytes());
    }
    Some((hash, entries.len()))
}

fn runtime_env_probe_error(reason: impl Into<String>) -> RuntimeEnvSnapshot {
    let reason = reason.into();
    RuntimeEnvSnapshot {
        probe_error: Some(truncate_utf8_bytes(&reason, MAX_RUNTIME_ENV_FIELD_BYTES)),
        ..RuntimeEnvSnapshot::default()
    }
}

fn clamp_runtime_env_snapshot(snapshot: &mut RuntimeEnvSnapshot) {
    if let Some(value) = snapshot.python_version.as_mut() {
        *value = truncate_utf8_bytes(value, MAX_RUNTIME_ENV_FIELD_BYTES);
    }
    if let Some(value) = snapshot.torch_version.as_mut() {
        *value = truncate_utf8_bytes(value, MAX_RUNTIME_ENV_FIELD_BYTES);
    }
    if let Some(value) = snapshot.gpu_name.as_mut() {
        *value = truncate_utf8_bytes(value, MAX_RUNTIME_ENV_FIELD_BYTES);
    }
    if let Some(value) = snapshot.probe_error.as_mut() {
        *value = truncate_utf8_bytes(value, MAX_RUNTIME_ENV_FIELD_BYTES);
    }
}

pub(crate) fn parse_runtime_env_probe_stdout(bytes: &[u8]) -> Result<RuntimeEnvSnapshot, String> {
    if bytes.len() > MAX_RUNTIME_ENV_PROBE_STDOUT_BYTES {
        return Err("probe_output_too_large".to_owned());
    }
    let text = std::str::from_utf8(bytes).map_err(|_| "probe_invalid_utf8".to_owned())?;
    let mut snapshot: RuntimeEnvSnapshot =
        serde_json::from_str(text).map_err(|_| "probe_invalid_json".to_owned())?;
    if snapshot.python_version.is_none() {
        return Err("probe_missing_python_version".to_owned());
    }
    clamp_runtime_env_snapshot(&mut snapshot);
    Ok(snapshot)
}

async fn probe_runtime_env_candidates() -> RuntimeEnvSnapshot {
    let candidates: &[&str] = if cfg!(windows) {
        &["python", "python3"]
    } else {
        &["python3", "python"]
    };
    let mut last_error = "python_not_found".to_owned();
    for candidate in candidates {
        let mut command = tokio::process::Command::new(candidate);
        command
            .arg("-c")
            .arg(PYTHON_RUNTIME_ENV_PROBE_SCRIPT)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(err) => {
                last_error = format!("spawn_{candidate}_failed:{err}");
                continue;
            }
        };
        let Some(mut stdout) = child.stdout.take() else {
            let _ = child.kill().await;
            last_error = format!("{candidate}_missing_stdout");
            continue;
        };
        let mut stdout_bytes = Vec::new();
        let read_limit = u64::try_from(MAX_RUNTIME_ENV_PROBE_STDOUT_BYTES)
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        if let Err(err) = (&mut stdout)
            .take(read_limit)
            .read_to_end(&mut stdout_bytes)
            .await
        {
            let _ = child.kill().await;
            last_error = format!("{candidate}_stdout_read_failed:{err}");
            continue;
        }
        if stdout_bytes.len() > MAX_RUNTIME_ENV_PROBE_STDOUT_BYTES {
            let _ = child.kill().await;
            return runtime_env_probe_error("probe_output_too_large");
        }
        let status = match child.wait().await {
            Ok(status) => status,
            Err(err) => {
                last_error = format!("{candidate}_wait_failed:{err}");
                continue;
            }
        };
        if !status.success() {
            last_error = format!("{candidate}_exit_failed");
            continue;
        }
        match parse_runtime_env_probe_stdout(&stdout_bytes) {
            Ok(snapshot) => return snapshot,
            Err(err) => {
                last_error = format!("{candidate}_{err}");
            }
        }
    }
    runtime_env_probe_error(last_error)
}

async fn probe_runtime_env_async() -> RuntimeEnvSnapshot {
    match tokio::time::timeout(
        Duration::from_secs(RUNTIME_ENV_PROBE_TIMEOUT_SECS),
        probe_runtime_env_candidates(),
    )
    .await
    {
        Ok(snapshot) => snapshot,
        Err(_) => runtime_env_probe_error("probe_timeout"),
    }
}

fn probe_runtime_env_on_current_thread() -> RuntimeEnvSnapshot {
    match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime.block_on(probe_runtime_env_async()),
        Err(err) => runtime_env_probe_error(format!("runtime_init_failed:{err}")),
    }
}

fn probe_runtime_env_on_dedicated_thread() -> RuntimeEnvSnapshot {
    match std::thread::Builder::new()
        .name("siftrun-env-probe".to_owned())
        .spawn(probe_runtime_env_on_current_thread)
    {
        Ok(handle) => handle
            .join()
            .unwrap_or_else(|_| runtime_env_probe_error("probe_thread_panicked")),
        Err(err) => runtime_env_probe_error(format!("probe_thread_spawn_failed:{err}")),
    }
}

async fn wait_for_entry(entry: &ActiveTaskEntry) {
    loop {
        let notified = entry.done.notified();
        if entry.finished.load(Ordering::Acquire) {
            return;
        }
        notified.await;
    }
}

fn build_raw_log_artifact_paths(
    config: &WorkerConfig,
    exp_id: &ExperimentId,
) -> (Option<ArtifactRef>, Option<PathBuf>) {
    let Ok(artifacts_dir) = validate_relative_path(&config.workspace.artifacts_rel_dir) else {
        return (None, None);
    };
    let rel = if artifacts_dir == "." {
        format!("{}.raw.log", exp_id.as_str())
    } else {
        format!("{artifacts_dir}/{}.raw.log", exp_id.as_str())
    };
    let Ok(artifact_ref) = ArtifactRef::new(&rel) else {
        return (None, None);
    };
    let abs = config.workspace_root.join(artifact_ref.as_str());
    (Some(artifact_ref), Some(abs))
}

fn chunks_to_line_views(chunks: &[LogChunkRecord], max_lines: usize) -> Vec<LogLineView> {
    let mut lines = Vec::new();
    for chunk in chunks {
        if chunk.content_text.is_empty() {
            continue;
        }
        for line in chunk.content_text.lines() {
            if lines.len() >= max_lines {
                return lines;
            }
            lines.push(LogLineView {
                seq: chunk.seq,
                stream: chunk.stream,
                text: truncate_utf8_bytes(line, MAX_LINE_VIEW_BYTES),
            });
        }
    }
    lines
}

fn validate_bounded_limit(
    requested: Option<u32>,
    default_limit: u32,
    max_limit: u32,
    field_name: &str,
) -> Result<u32, CoreError> {
    match requested {
        None => Ok(default_limit),
        Some(0) => Err(CoreError::InvalidInput(format!(
            "{field_name} must be at least 1"
        ))),
        Some(value) => Ok(value.min(max_limit)),
    }
}

fn validate_optional_idempotency_key(key: Option<String>) -> Result<Option<String>, CoreError> {
    let Some(raw) = key else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CoreError::InvalidInput(
            "idempotency_key must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_ID_LEN {
        return Err(CoreError::InvalidInput(format!(
            "idempotency_key length exceeds limit {MAX_ID_LEN}"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(CoreError::InvalidInput(
            "idempotency_key must not contain control characters".to_owned(),
        ));
    }
    Ok(Some(trimmed.to_owned()))
}

fn validate_optional_reason(reason: Option<String>) -> Result<Option<String>, CoreError> {
    let Some(raw) = reason else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().count() > MAX_REASON_LEN {
        return Err(CoreError::InvalidInput(format!(
            "reason exceeds limit {MAX_REASON_LEN} characters"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(CoreError::InvalidInput(
            "reason must not contain control characters".to_owned(),
        ));
    }
    Ok(Some(trimmed.to_owned()))
}

fn validate_target_spec(target: &ExecTargetSpec) -> Result<(), CoreError> {
    if let ExecTargetSpec::Ssh { profile } = target
        && profile.trim().is_empty()
    {
        return Err(CoreError::InvalidInput(
            "ssh target profile must not be empty".to_owned(),
        ));
    }
    Ok(())
}

fn require_exp_id(exp_id: Option<ExperimentId>, action: &str) -> Result<ExperimentId, CoreError> {
    exp_id.ok_or_else(|| {
        CoreError::InvalidInput(format!("exp_id is required for control action: {action}"))
    })
}
