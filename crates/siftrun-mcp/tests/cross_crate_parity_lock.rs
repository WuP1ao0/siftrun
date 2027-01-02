use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::fmt::Write as _;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use siftrun_core::{
    ArtifactChangeKind, ArtifactEntry, AuditMode, AuditRequest, AuditSummary, AuditVerdict, Clock,
    CommandExecutor, CompressionStats, CoreError, EnvelopeStatus, ExecTargetSpec, ExpSubmitInput,
    ExperimentBrief, ExperimentEventRecord, ExperimentId, ExperimentRecord, ExperimentStatus,
    ExperimentStore, ExtractedMetric, LogAndMetricsData, LogAndMetricsInput, LogChunkRecord,
    LogProcessor, LogQueryMode, LogStream, MAX_ENVELOPE_BYTES, MetricQuery, MetricRecord,
    MetricSpecialValue, NewExperiment, NewLogChunk, PaperAuditor, ProcessedLogChunk, RequestId,
    ResponseEnvelope, StatusTransition, SystemClock, WorkspaceConfig, WorkspaceId, WorkspaceRecord,
};
use siftrun_exec::{LocalExecutor, build_remote_exec_command};
use siftrun_log::DeterministicLogProcessor;
use siftrun_store::SqliteExperimentStore;
use siftrun_worker::{
    ManuSiftAdapter, ManuSiftAdapterConfig, NoopPaperAuditor, WorkerConfig, WorkerRuntime,
    executors_from_iter,
};

static TEMP_WORKSPACE_SEQ: AtomicU64 = AtomicU64::new(1);

const WARMUP_TOKENS: [&str; 10] = [
    "amber", "birch", "cedar", "delta", "ember", "flint", "grove", "hazel", "ivory", "jasper",
];

const TEARDOWN_TOKENS: [&str; 35] = [
    "acorn", "basalt", "canyon", "drift", "elmwood", "fjord", "glacier", "harbor", "islet",
    "juniper", "kelp", "lagoon", "meadow", "nebula", "orchard", "pebble", "quartz", "ridge",
    "spruce", "thicket", "upland", "valley", "willow", "xylem", "yarrow", "zephyr", "alder",
    "boulder", "clover", "dune", "estuary", "fern", "granite", "heather", "larch",
];

struct PositiveFatalCase {
    case_id: &'static str,
    stream: LogStream,
    fatal_payload: &'static str,
    expected_sentinels: &'static [&'static str],
}

struct NegativeBenignCase {
    case_id: &'static str,
    stream: LogStream,
    payload: &'static str,
}

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let seq = TEMP_WORKSPACE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "siftrun_parity_lock_{label}_{}_{seq}_{nanos}",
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
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn make_worker(
    ws_root: &Path,
    store: Arc<dyn ExperimentStore>,
) -> Result<WorkerRuntime, Box<dyn Error>> {
    let ws_cfg = WorkspaceConfig::default_for_workspace(WorkspaceId::new("default")?);
    let worker_cfg = WorkerConfig::from_workspace(ws_root.to_path_buf(), ws_cfg);
    let executors =
        executors_from_iter([Arc::new(LocalExecutor::new()) as Arc<dyn CommandExecutor>]);
    let log_processor: Arc<dyn LogProcessor> = Arc::new(DeterministicLogProcessor::new());
    let auditor: Arc<dyn PaperAuditor> = Arc::new(NoopPaperAuditor);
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

fn register_experiment(
    store: &SqliteExperimentStore,
    exp_id_raw: &str,
    name: &str,
    created_at_ms: i64,
) -> Result<ExperimentId, Box<dyn Error>> {
    let exp_id = ExperimentId::new(exp_id_raw)?;
    store.create_experiment(&NewExperiment {
        exp_id: exp_id.clone(),
        workspace_id: WorkspaceId::new("default")?,
        name: name.to_owned(),
        idempotency_key: None,
        command: vec!["python".to_owned(), "train.py".to_owned()],
        cwd_rel: ".".to_owned(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 60,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms,
    })?;
    Ok(exp_id)
}

fn persist_processed_chunk(
    store: &SqliteExperimentStore,
    exp_id: &ExperimentId,
    seq: u64,
    created_at_ms: i64,
    processed: &ProcessedLogChunk,
) -> Result<(), Box<dyn Error>> {
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: processed.stream,
        seq,
        raw_bytes: processed.raw_bytes,
        compacted_bytes: processed.compacted_bytes,
        raw_line_count: processed.raw_line_count,
        compacted_line_count: processed.compacted_line_count,
        has_fatal_trace: processed.has_fatal_trace,
        content_text: processed.compacted_text.clone(),
        artifact_ref: None,
        created_at_ms,
    })?;
    Ok(())
}

fn persist_raw_chunk(
    store: &SqliteExperimentStore,
    exp_id: &ExperimentId,
    stream: LogStream,
    seq: u64,
    created_at_ms: i64,
    content: &str,
    has_fatal_trace: bool,
) -> Result<(), Box<dyn Error>> {
    let line_count = content.lines().count();
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream,
        seq,
        raw_bytes: content.len(),
        compacted_bytes: content.len(),
        raw_line_count: line_count,
        compacted_line_count: line_count,
        has_fatal_trace,
        content_text: content.to_owned(),
        artifact_ref: None,
        created_at_ms,
    })?;
    Ok(())
}

fn build_padded_fatal_chunk(fatal_payload: &str) -> String {
    let mut raw = String::with_capacity(2048);
    for token in WARMUP_TOKENS {
        let _ = writeln!(raw, "warmup_stage {token} ready_ok");
    }
    raw.push_str(fatal_payload.trim_end_matches('\n'));
    raw.push('\n');
    for token in TEARDOWN_TOKENS {
        let _ = writeln!(raw, "teardown_stage {token} flush_ok");
    }
    raw
}

fn build_padded_negative_chunk(payload: &str) -> String {
    let mut raw = String::with_capacity(1536);
    raw.push_str(payload.trim_end_matches('\n'));
    raw.push('\n');
    for token in TEARDOWN_TOKENS {
        let _ = writeln!(raw, "teardown_stage {token} flush_ok");
    }
    raw
}

fn positive_fatal_corpus() -> Vec<PositiveFatalCase> {
    vec![
        PositiveFatalCase {
            case_id: "python_traceback_runtime_error",
            stream: LogStream::Stderr,
            fatal_payload: concat!(
                "Traceback (most recent call last):\n",
                "  File \"train.py\", line 12, in <module>\n",
                "    out = layer(x)\n",
                "RuntimeError: shape mismatch",
            ),
            expected_sentinels: &["RuntimeError: shape mismatch"],
        },
        PositiveFatalCase {
            case_id: "torch_cuda_oom",
            stream: LogStream::Stderr,
            fatal_payload: "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB",
            expected_sentinels: &["CUDA out of memory. Tried to allocate 4.00 GiB"],
        },
        PositiveFatalCase {
            case_id: "cuda_assertion_failed",
            stream: LogStream::Stderr,
            fatal_payload: "Assertion `srcIndex < srcSelectDimSize` failed.",
            expected_sentinels: &["Assertion `srcIndex < srcSelectDimSize` failed."],
        },
        PositiveFatalCase {
            case_id: "libstdcxx_terminate_what",
            stream: LogStream::Stderr,
            fatal_payload: concat!(
                "terminate called after throwing an instance of 'c10::Error'\n",
                "  what():  CUDA allocator failed",
            ),
            expected_sentinels: &["what():  CUDA allocator failed"],
        },
        PositiveFatalCase {
            case_id: "torch_dynamo_backend_compiler_failed",
            stream: LogStream::Stderr,
            fatal_payload: concat!(
                "torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised:\n",
                "  Lowering failure",
            ),
            expected_sentinels: &["BackendCompilerFailed"],
        },
        PositiveFatalCase {
            case_id: "llvm_asan_heap_buffer_overflow",
            stream: LogStream::Stderr,
            fatal_payload: concat!(
                "==12345==ERROR: AddressSanitizer: heap-buffer-overflow\n",
                "    #0 0x7f12 in kernel csrc/op.cu:88",
            ),
            expected_sentinels: &["AddressSanitizer: heap-buffer-overflow"],
        },
        PositiveFatalCase {
            case_id: "llvm_ubsan_deadlysignal",
            stream: LogStream::Stderr,
            fatal_payload: concat!(
                "src/math.cpp:42:12: runtime error: signed integer overflow\n",
                "==23456==ERROR: UndefinedBehaviorSanitizer:DEADLYSIGNAL",
            ),
            expected_sentinels: &["UndefinedBehaviorSanitizer:DEADLYSIGNAL"],
        },
        PositiveFatalCase {
            case_id: "curl_dns_error_6",
            stream: LogStream::Stderr,
            fatal_payload: "curl: (6) Could not resolve host: example.invalid",
            expected_sentinels: &["curl: (6) Could not resolve host: example.invalid"],
        },
        PositiveFatalCase {
            case_id: "curl_http_error_22",
            stream: LogStream::Stderr,
            fatal_payload: "curl: (22) The requested URL returned error: 404",
            expected_sentinels: &["curl: (22) The requested URL returned error: 404"],
        },
        PositiveFatalCase {
            case_id: "enospc_no_space_left",
            stream: LogStream::Stderr,
            fatal_payload: "No space left on device",
            expected_sentinels: &["No space left on device"],
        },
        PositiveFatalCase {
            case_id: "edquot_disk_quota_exceeded",
            stream: LogStream::Stdout,
            fatal_payload: "Disk quota exceeded",
            expected_sentinels: &["Disk quota exceeded"],
        },
        PositiveFatalCase {
            case_id: "ssh_permission_denied_publickey",
            stream: LogStream::Stderr,
            fatal_payload: "git@github.com: Permission denied (publickey).",
            expected_sentinels: &["Permission denied (publickey)."],
        },
        PositiveFatalCase {
            case_id: "fs_permission_denied_path",
            stream: LogStream::Stderr,
            fatal_payload: "/mnt/data/train.pt: Permission denied",
            expected_sentinels: &["/mnt/data/train.pt: Permission denied"],
        },
        PositiveFatalCase {
            case_id: "bare_aborted",
            stream: LogStream::Stderr,
            fatal_payload: "Aborted",
            expected_sentinels: &["Aborted"],
        },
        PositiveFatalCase {
            case_id: "shell_line_pid_aborted",
            stream: LogStream::Stderr,
            fatal_payload: "run.sh: line 12: 4512 Aborted   python train.py",
            expected_sentinels: &["4512 Aborted"],
        },
        PositiveFatalCase {
            case_id: "openmpi_rank_signal_9_killed",
            stream: LogStream::Stderr,
            fatal_payload: "mpirun noticed that process rank 3 with PID 0 on node gpu01 exited on signal 9 (Killed).",
            expected_sentinels: &["exited on signal 9 (Killed)."],
        },
        PositiveFatalCase {
            case_id: "shell_line_pid_killed",
            stream: LogStream::Stderr,
            fatal_payload: "run_train.sh: line 42: 18492 Killed   python train.py",
            expected_sentinels: &["18492 Killed"],
        },
        PositiveFatalCase {
            case_id: "floating_point_exception",
            stream: LogStream::Stderr,
            fatal_payload: "Floating point exception (core dumped)",
            expected_sentinels: &["Floating point exception (core dumped)"],
        },
        PositiveFatalCase {
            case_id: "sigfpe_signal",
            stream: LogStream::Stdout,
            fatal_payload: "worker rank 0 terminated with SIGFPE during scaling",
            expected_sentinels: &["SIGFPE"],
        },
        PositiveFatalCase {
            case_id: "sigsegv_signal",
            stream: LogStream::Stderr,
            fatal_payload: "worker rank 0 crashed with SIGSEGV at 0x0",
            expected_sentinels: &["SIGSEGV"],
        },
        PositiveFatalCase {
            case_id: "segmentation_fault_core_dumped",
            stream: LogStream::Stderr,
            fatal_payload: "Segmentation fault (core dumped)",
            expected_sentinels: &["Segmentation fault (core dumped)"],
        },
        PositiveFatalCase {
            case_id: "bus_error_core_dumped",
            stream: LogStream::Stdout,
            fatal_payload: "Bus error (core dumped)",
            expected_sentinels: &["Bus error (core dumped)"],
        },
        PositiveFatalCase {
            case_id: "hydra_could_not_override",
            stream: LogStream::Stderr,
            fatal_payload: "Could not override 'model.lr'.",
            expected_sentinels: &["Could not override 'model.lr'."],
        },
        PositiveFatalCase {
            case_id: "omegaconf_key_not_in_struct",
            stream: LogStream::Stderr,
            fatal_payload: "Key 'foo' is not in struct",
            expected_sentinels: &["Key 'foo' is not in struct"],
        },
        PositiveFatalCase {
            case_id: "cmake_error_at",
            stream: LogStream::Stderr,
            fatal_payload: "CMake Error at CMakeLists.txt:12 (find_package):",
            expected_sentinels: &["CMake Error at CMakeLists.txt:12"],
        },
        PositiveFatalCase {
            case_id: "linker_ld_returned_1",
            stream: LogStream::Stderr,
            fatal_payload: "collect2: error: ld returned 1 exit status",
            expected_sentinels: &["ld returned 1 exit status"],
        },
        PositiveFatalCase {
            case_id: "ninja_build_stopped",
            stream: LogStream::Stdout,
            fatal_payload: "ninja: build stopped: subcommand failed.",
            expected_sentinels: &["ninja: build stopped: subcommand failed."],
        },
        PositiveFatalCase {
            case_id: "gnu_make_error_2",
            stream: LogStream::Stderr,
            fatal_payload: "make: *** [Makefile:10: all] Error 2",
            expected_sentinels: &["make: *** [Makefile:10: all] Error 2"],
        },
        PositiveFatalCase {
            case_id: "rustc_error_code_e0308",
            stream: LogStream::Stderr,
            fatal_payload: "error[E0308]: mismatched types",
            expected_sentinels: &["error[E0308]: mismatched types"],
        },
        PositiveFatalCase {
            case_id: "einops_error",
            stream: LogStream::Stderr,
            fatal_payload: "einops.EinopsError: Error while processing rearrange-reduction pattern",
            expected_sentinels: &["einops.EinopsError:"],
        },
        PositiveFatalCase {
            case_id: "pydantic_validation_error",
            stream: LogStream::Stderr,
            fatal_payload: "pydantic_core._pydantic_core.ValidationError: 1 validation error for Config",
            expected_sentinels: &["ValidationError: 1 validation error for Config"],
        },
        PositiveFatalCase {
            case_id: "abseil_check_failed",
            stream: LogStream::Stderr,
            fatal_payload: "F0101 12:00:00.000000 1234 op.cc:42] Check failed: x > 0",
            expected_sentinels: &["Check failed: x > 0"],
        },
        PositiveFatalCase {
            case_id: "xla_tf_failed_precondition",
            stream: LogStream::Stderr,
            fatal_payload: "FAILED_PRECONDITION: DNN library is not found.",
            expected_sentinels: &["FAILED_PRECONDITION: DNN library is not found."],
        },
        PositiveFatalCase {
            case_id: "tar_error_not_recoverable",
            stream: LogStream::Stderr,
            fatal_payload: "tar: Error is not recoverable: exiting now",
            expected_sentinels: &["tar: Error is not recoverable: exiting now"],
        },
        PositiveFatalCase {
            case_id: "pytest_failed_line",
            stream: LogStream::Stdout,
            fatal_payload: "FAILED tests/test_x.py::test_y - AssertionError",
            expected_sentinels: &["FAILED tests/test_x.py::test_y - AssertionError"],
        },
        PositiveFatalCase {
            case_id: "pytest_assertion_diff",
            stream: LogStream::Stdout,
            fatal_payload: "E       assert 1 == 2",
            expected_sentinels: &["E       assert 1 == 2"],
        },
        PositiveFatalCase {
            case_id: "siftrun_execution_error",
            stream: LogStream::Stderr,
            fatal_payload: "[siftrun] execution_error: failed to spawn process",
            expected_sentinels: &["[siftrun] execution_error: failed to spawn process"],
        },
        PositiveFatalCase {
            case_id: "c23_python_cant_open_file",
            stream: LogStream::Stderr,
            fatal_payload: "python3: can't open file '/workspace/train.py': [Errno 2] No such file or directory",
            expected_sentinels: &[
                "python3: can't open file '/workspace/train.py': [Errno 2] No such file or directory",
            ],
        },
        PositiveFatalCase {
            case_id: "c23_env_crlf_shebang_enoent",
            stream: LogStream::Stderr,
            fatal_payload: "/usr/bin/env: 'python3\\r': No such file or directory",
            expected_sentinels: &["/usr/bin/env: 'python3\\r': No such file or directory"],
        },
        PositiveFatalCase {
            case_id: "c23_bash_script_enoent",
            stream: LogStream::Stderr,
            fatal_payload: "bash: ./scripts/train.sh: No such file or directory",
            expected_sentinels: &["bash: ./scripts/train.sh: No such file or directory"],
        },
        PositiveFatalCase {
            case_id: "c23_nvcc_fatal_multi_space",
            stream: LogStream::Stderr,
            fatal_payload: "nvcc fatal   : Unsupported gpu architecture 'compute_90'",
            expected_sentinels: &["nvcc fatal   : Unsupported gpu architecture 'compute_90'"],
        },
        PositiveFatalCase {
            case_id: "c23_apt_unable_to_locate_package",
            stream: LogStream::Stderr,
            fatal_payload: "E: Unable to locate package flash-attn-cuda",
            expected_sentinels: &["E: Unable to locate package flash-attn-cuda"],
        },
        PositiveFatalCase {
            case_id: "c23_pytest_error_collecting",
            stream: LogStream::Stdout,
            fatal_payload: "ERROR collecting tests/test_model.py",
            expected_sentinels: &["ERROR collecting tests/test_model.py"],
        },
        PositiveFatalCase {
            case_id: "c23_conda_resolve_package_not_found",
            stream: LogStream::Stderr,
            fatal_payload: "ResolvePackageNotFound:\n  - flash-attn==2.6.3",
            expected_sentinels: &["ResolvePackageNotFound:", "  - flash-attn==2.6.3"],
        },
        PositiveFatalCase {
            case_id: "c24_latex_undefined_control_sequence",
            stream: LogStream::Stderr,
            fatal_payload: "! Undefined control sequence.\nl.42 \\badmacro{x}",
            expected_sentinels: &["! Undefined control sequence.", "l.42 \\badmacro{x}"],
        },
        PositiveFatalCase {
            case_id: "c24_latex_emergency_stop",
            stream: LogStream::Stdout,
            fatal_payload: "! Emergency stop.",
            expected_sentinels: &["! Emergency stop."],
        },
        PositiveFatalCase {
            case_id: "c24_latex_missing_dollar",
            stream: LogStream::Stdout,
            fatal_payload: "! Missing $ inserted.",
            expected_sentinels: &["! Missing $ inserted."],
        },
        PositiveFatalCase {
            case_id: "c24_latex_extra_brace",
            stream: LogStream::Stdout,
            fatal_payload: "! Extra }, or forgotten $.",
            expected_sentinels: &["! Extra }, or forgotten $."],
        },
        PositiveFatalCase {
            case_id: "c24_latex_misplaced_alignment_tab",
            stream: LogStream::Stdout,
            fatal_payload: "! Misplaced alignment tab character &.",
            expected_sentinels: &["! Misplaced alignment tab character &."],
        },
        PositiveFatalCase {
            case_id: "c24_latex_runaway_argument",
            stream: LogStream::Stdout,
            fatal_payload: "! Runaway argument?",
            expected_sentinels: &["! Runaway argument?"],
        },
        PositiveFatalCase {
            case_id: "c24_latex_file_ended_scanning",
            stream: LogStream::Stdout,
            fatal_payload: "! File ended while scanning use of \\foo.",
            expected_sentinels: &["! File ended while scanning use of \\foo."],
        },
        PositiveFatalCase {
            case_id: "c24_latex_too_many_braces",
            stream: LogStream::Stdout,
            fatal_payload: "! Too many }'s.",
            expected_sentinels: &["! Too many }'s."],
        },
        PositiveFatalCase {
            case_id: "c24_latex_error_file_not_found",
            stream: LogStream::Stdout,
            fatal_payload: "! LaTeX Error: File 'foo.sty' not found.",
            expected_sentinels: &["! LaTeX Error: File 'foo.sty' not found."],
        },
        PositiveFatalCase {
            case_id: "c24_latex_package_error",
            stream: LogStream::Stdout,
            fatal_payload: "! Package hyperref Error: Wrong driver.",
            expected_sentinels: &["! Package hyperref Error: Wrong driver."],
        },
        PositiveFatalCase {
            case_id: "c24_oom_killed_process",
            stream: LogStream::Stderr,
            fatal_payload: "Out of memory: Killed process 18492 (python)",
            expected_sentinels: &["Out of memory: Killed process 18492 (python)"],
        },
        PositiveFatalCase {
            case_id: "c25_torchrun_elastic_failed",
            stream: LogStream::Stderr,
            fatal_payload: "torch/distributed/elastic/multiprocessing/api.py: failed (exitcode: -9) local_rank: 2",
            expected_sentinels: &[
                "torch/distributed/elastic/multiprocessing/api.py: failed (exitcode: -9) local_rank: 2",
            ],
        },
        PositiveFatalCase {
            case_id: "c25_rust_cargo_test_case_failed",
            stream: LogStream::Stdout,
            fatal_payload: "test engine::tests::bad_shape ... FAILED",
            expected_sentinels: &["test engine::tests::bad_shape ... FAILED"],
        },
        PositiveFatalCase {
            case_id: "c25_rust_cargo_test_summary_failed",
            stream: LogStream::Stdout,
            fatal_payload: "test result: FAILED. 12 passed; 1 failed",
            expected_sentinels: &["test result: FAILED. 12 passed; 1 failed"],
        },
        PositiveFatalCase {
            case_id: "c25_go_test_fail",
            stream: LogStream::Stdout,
            fatal_payload: "--- FAIL: TestTrainLoop (0.14s)",
            expected_sentinels: &["--- FAIL: TestTrainLoop (0.14s)"],
        },
        PositiveFatalCase {
            case_id: "c25_r_error_in",
            stream: LogStream::Stderr,
            fatal_payload: "Error in lm(y ~ x): object 'y' not found",
            expected_sentinels: &["Error in lm(y ~ x): object 'y' not found"],
        },
        PositiveFatalCase {
            case_id: "c25_r_execution_halted",
            stream: LogStream::Stderr,
            fatal_payload: "Execution halted",
            expected_sentinels: &["Execution halted"],
        },
        PositiveFatalCase {
            case_id: "c25_docker_daemon_error",
            stream: LogStream::Stderr,
            fatal_payload: "Error response from daemon: pull access denied for private/image",
            expected_sentinels: &[
                "Error response from daemon: pull access denied for private/image",
            ],
        },
        PositiveFatalCase {
            case_id: "c25_oci_runtime_create_failed",
            stream: LogStream::Stderr,
            fatal_payload: "OCI runtime create failed: container_linux.go:380",
            expected_sentinels: &["OCI runtime create failed: container_linux.go:380"],
        },
        PositiveFatalCase {
            case_id: "c25_nvml_driver_mismatch",
            stream: LogStream::Stderr,
            fatal_payload: "Failed to initialize NVML: Driver/library version mismatch",
            expected_sentinels: &["Failed to initialize NVML: Driver/library version mismatch"],
        },
        PositiveFatalCase {
            case_id: "c25_bibtex_open_database_file",
            stream: LogStream::Stdout,
            fatal_payload: "I couldn't open database file refs.bib",
            expected_sentinels: &["I couldn't open database file refs.bib"],
        },
        PositiveFatalCase {
            case_id: "c25_latexmk_errors",
            stream: LogStream::Stderr,
            fatal_payload: "Latexmk: Errors, so I did not complete making targets",
            expected_sentinels: &["Latexmk: Errors, so I did not complete making targets"],
        },
        PositiveFatalCase {
            case_id: "c26_glibc_double_free_corruption",
            stream: LogStream::Stderr,
            fatal_payload: "double free or corruption (out)",
            expected_sentinels: &["double free or corruption (out)"],
        },
        PositiveFatalCase {
            case_id: "c26_glibc_malloc_corrupted_top_size",
            stream: LogStream::Stderr,
            fatal_payload: "malloc(): corrupted top size",
            expected_sentinels: &["malloc(): corrupted top size"],
        },
        PositiveFatalCase {
            case_id: "c26_glibc_free_invalid_pointer",
            stream: LogStream::Stderr,
            fatal_payload: "free(): invalid pointer",
            expected_sentinels: &["free(): invalid pointer"],
        },
        PositiveFatalCase {
            case_id: "c26_glibc_munmap_chunk_invalid_pointer",
            stream: LogStream::Stderr,
            fatal_payload: "munmap_chunk(): invalid pointer",
            expected_sentinels: &["munmap_chunk(): invalid pointer"],
        },
        PositiveFatalCase {
            case_id: "c26_glibc_corrupted_size_vs_prev_size",
            stream: LogStream::Stderr,
            fatal_payload: "corrupted size vs. prev_size",
            expected_sentinels: &["corrupted size vs. prev_size"],
        },
        PositiveFatalCase {
            case_id: "c26_cpp_pure_virtual_method_called",
            stream: LogStream::Stderr,
            fatal_payload: "pure virtual method called",
            expected_sentinels: &["pure virtual method called"],
        },
        PositiveFatalCase {
            case_id: "c26_uv_ascii_no_solution",
            stream: LogStream::Stderr,
            fatal_payload: "x No solution found when resolving dependencies:",
            expected_sentinels: &["x No solution found when resolving dependencies:"],
        },
        PositiveFatalCase {
            case_id: "c26_uv_unicode_no_solution",
            stream: LogStream::Stderr,
            fatal_payload: "\u{00d7} No solution found when resolving dependencies:",
            expected_sentinels: &["\u{00d7} No solution found when resolving dependencies:"],
        },
        PositiveFatalCase {
            case_id: "c26_pip_error_no_matching_distribution",
            stream: LogStream::Stderr,
            fatal_payload: "ERROR: No matching distribution found for flash-attn==9.9.9",
            expected_sentinels: &["ERROR: No matching distribution found for flash-attn==9.9.9"],
        },
        PositiveFatalCase {
            case_id: "c26_pip_bare_no_matching_distribution",
            stream: LogStream::Stderr,
            fatal_payload: "No matching distribution found for flash-attn==9.9.9",
            expected_sentinels: &["No matching distribution found for flash-attn==9.9.9"],
        },
        PositiveFatalCase {
            case_id: "c28_slurm_preempt_cancelled",
            stream: LogStream::Stderr,
            fatal_payload: "slurmstepd: error: *** JOB 98123 ON gpu04 CANCELLED AT 2026-12-31T09:10:00 DUE TO PREEMPTION ***",
            expected_sentinels: &["DUE TO PREEMPTION"],
        },
        PositiveFatalCase {
            case_id: "c28_slurm_node_failure",
            stream: LogStream::Stderr,
            fatal_payload: "srun: error: node07: task 0: *** JOB 98124 CANCELLED DUE TO NODE FAILURE ***",
            expected_sentinels: &["DUE TO NODE FAILURE"],
        },
        PositiveFatalCase {
            case_id: "c28_onnxruntime_cuda_oom",
            stream: LogStream::Stderr,
            fatal_payload: "[E:onnxruntime:Default, cuda_call.cc:118] CUDA failure 2: out of memory",
            expected_sentinels: &[
                "[E:onnxruntime:Default, cuda_call.cc:118] CUDA failure 2: out of memory",
            ],
        },
        PositiveFatalCase {
            case_id: "c28_npm_err_eresolve",
            stream: LogStream::Stderr,
            fatal_payload: "npm ERR! code ERESOLVE",
            expected_sentinels: &["npm ERR! code ERESOLVE"],
        },
        PositiveFatalCase {
            case_id: "c28_npm_error_e404",
            stream: LogStream::Stderr,
            fatal_payload: "npm error code E404",
            expected_sentinels: &["npm error code E404"],
        },
        PositiveFatalCase {
            case_id: "c28_dns_name_resolution_error",
            stream: LogStream::Stderr,
            fatal_payload: "urllib3.exceptions.NameResolutionError: Temporary failure in name resolution",
            expected_sentinels: &["Temporary failure in name resolution"],
        },
        PositiveFatalCase {
            case_id: "c28_errno30_read_only_fs",
            stream: LogStream::Stderr,
            fatal_payload: "OSError: [Errno 30] Read-only file system: '/mnt/ckpt/model.pt'",
            expected_sentinels: &["Read-only file system"],
        },
        PositiveFatalCase {
            case_id: "c29_os_eaddrinuse",
            stream: LogStream::Stderr,
            fatal_payload: "OSError: [Errno 98] Address already in use",
            expected_sentinels: &["Address already in use"],
        },
        PositiveFatalCase {
            case_id: "c29_os_emfile",
            stream: LogStream::Stderr,
            fatal_payload: "OSError: [Errno 24] Too many open files",
            expected_sentinels: &["Too many open files"],
        },
        PositiveFatalCase {
            case_id: "c29_os_enomem",
            stream: LogStream::Stderr,
            fatal_payload: "OSError: [Errno 12] Cannot allocate memory",
            expected_sentinels: &["Cannot allocate memory"],
        },
        PositiveFatalCase {
            case_id: "c29_os_sigill",
            stream: LogStream::Stderr,
            fatal_payload: "Illegal instruction (core dumped)",
            expected_sentinels: &["Illegal instruction (core dumped)"],
        },
        PositiveFatalCase {
            case_id: "c29_os_econnreset",
            stream: LogStream::Stderr,
            fatal_payload: "ConnectionResetError: [Errno 104] Connection reset by peer",
            expected_sentinels: &["Connection reset by peer"],
        },
        PositiveFatalCase {
            case_id: "c29_lander_npm_err_lower",
            stream: LogStream::Stderr,
            fatal_payload: "npm err! missing script: build",
            expected_sentinels: &["npm err! missing script: build"],
        },
        PositiveFatalCase {
            case_id: "c29_lander_slurmstepd_preempted",
            stream: LogStream::Stderr,
            fatal_payload: "slurmstepd: job 42 preempted by higher priority partition",
            expected_sentinels: &["job 42 preempted by higher priority partition"],
        },
        PositiveFatalCase {
            case_id: "c30_abi_glibcxx_not_found",
            stream: LogStream::Stderr,
            fatal_payload: "ImportError: /lib/x86_64-linux-gnu/libstdc++.so.6: version 'GLIBCXX_3.4.30' not found",
            expected_sentinels: &["version 'GLIBCXX_3.4.30' not found"],
        },
        PositiveFatalCase {
            case_id: "c30_abi_glibc_backtick_not_found",
            stream: LogStream::Stderr,
            fatal_payload: "/lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.34' not found (required by _ext.so)",
            expected_sentinels: &["version `GLIBC_2.34' not found"],
        },
        PositiveFatalCase {
            case_id: "c30_abi_undefined_symbol",
            stream: LogStream::Stderr,
            fatal_payload: "ImportError: /opt/venv/lib/python3.11/site-packages/_C.so: undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb",
            expected_sentinels: &[
                "undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb",
            ],
        },
        PositiveFatalCase {
            case_id: "c30_nccl_unhandled_system_error",
            stream: LogStream::Stderr,
            fatal_payload: "NCCL WARN Call to connect returned Connection refused, unhandled system error",
            expected_sentinels: &["unhandled system error"],
        },
        PositiveFatalCase {
            case_id: "c30_nccl_unhandled_cuda_error",
            stream: LogStream::Stderr,
            fatal_payload: "NCCL WARN Call to connect returned Connection refused, unhandled cuda error",
            expected_sentinels: &["unhandled cuda error"],
        },
        PositiveFatalCase {
            case_id: "c30_cuda_illegal_memory_access",
            stream: LogStream::Stderr,
            fatal_payload: "CUDA error: an illegal memory access was encountered",
            expected_sentinels: &["an illegal memory access was encountered"],
        },
        PositiveFatalCase {
            case_id: "c30_cuda_device_side_assert",
            stream: LogStream::Stderr,
            fatal_payload: "CUDA error: device-side assert triggered",
            expected_sentinels: &["device-side assert triggered"],
        },
        PositiveFatalCase {
            case_id: "c30_python_system_exit_2",
            stream: LogStream::Stderr,
            fatal_payload: "SystemExit: 2",
            expected_sentinels: &["SystemExit: 2"],
        },
        PositiveFatalCase {
            case_id: "c30_python_rank0_system_exit_1",
            stream: LogStream::Stderr,
            fatal_payload: "[rank0]: SystemExit: 1",
            expected_sentinels: &["SystemExit: 1"],
        },
        PositiveFatalCase {
            case_id: "c31_cuda_driver_insufficient",
            stream: LogStream::Stderr,
            fatal_payload: "RuntimeError: CUDA driver version is insufficient for CUDA runtime version",
            expected_sentinels: &["CUDA driver version is insufficient for CUDA runtime version"],
        },
        PositiveFatalCase {
            case_id: "c31_no_nvidia_driver",
            stream: LogStream::Stderr,
            fatal_payload: "RuntimeError: Found no NVIDIA driver on your system",
            expected_sentinels: &["Found no NVIDIA driver on your system"],
        },
        PositiveFatalCase {
            case_id: "c31_hf_gated_repo_401",
            stream: LogStream::Stderr,
            fatal_payload: "GatedRepoError: 401 Client Error: Cannot access gated repo for url https://huggingface.co/meta-llama/Llama-3-8B",
            expected_sentinels: &["Cannot access gated repo for url"],
        },
        PositiveFatalCase {
            case_id: "c31_http_429_too_many_requests",
            stream: LogStream::Stderr,
            fatal_payload: "HTTPError: 429 Too Many Requests",
            expected_sentinels: &["429 Too Many Requests"],
        },
        PositiveFatalCase {
            case_id: "c31_python_keyboard_interrupt",
            stream: LogStream::Stderr,
            fatal_payload: "KeyboardInterrupt",
            expected_sentinels: &["KeyboardInterrupt"],
        },
        PositiveFatalCase {
            case_id: "c31_python_rank0_keyboard_interrupt",
            stream: LogStream::Stderr,
            fatal_payload: "[rank0]: KeyboardInterrupt: user abort",
            expected_sentinels: &["KeyboardInterrupt: user abort"],
        },
        PositiveFatalCase {
            case_id: "c31_nccl_cpp_error",
            stream: LogStream::Stderr,
            fatal_payload: "[E1231 09:10:05.123456 ProcessGroupNCCL.cpp:1538] [Rank 3] Caught collective operation error on device 3",
            expected_sentinels: &["Caught collective operation error on device 3"],
        },
    ]
}

fn negative_benign_corpus() -> Vec<NegativeBenignCase> {
    vec![
        NegativeBenignCase {
            case_id: "info_step_metrics",
            stream: LogStream::Stdout,
            payload: "INFO step 100 loss=0.412 val_acc=0.91",
        },
        NegativeBenignCase {
            case_id: "test_assertion_passed",
            stream: LogStream::Stdout,
            payload: "test assertion passed cleanly",
        },
        NegativeBenignCase {
            case_id: "user_aborted_cleanly",
            stream: LogStream::Stderr,
            payload: "user aborted training cleanly",
        },
        NegativeBenignCase {
            case_id: "operation_aborted_by_user",
            stream: LogStream::Stdout,
            payload: "operation aborted by user request",
        },
        NegativeBenignCase {
            case_id: "permission_denied_retry_prose",
            stream: LogStream::Stderr,
            payload: "permission denied errors are caught by retry handler",
        },
        NegativeBenignCase {
            case_id: "permission_denied_count_zero",
            stream: LogStream::Stderr,
            payload: "INFO: permission denied_count=0",
        },
        NegativeBenignCase {
            case_id: "zero_aborted_tasks",
            stream: LogStream::Stdout,
            payload: "0 aborted tasks",
        },
        NegativeBenignCase {
            case_id: "zero_killed_workers",
            stream: LogStream::Stdout,
            payload: "0 killed workers",
        },
        NegativeBenignCase {
            case_id: "zero_aborted_tasks_and_zero_killed_workers",
            stream: LogStream::Stdout,
            payload: "0 aborted tasks and 0 killed workers",
        },
        NegativeBenignCase {
            case_id: "error_rate_metric",
            stream: LogStream::Stdout,
            payload: "error_rate: 0.02",
        },
        NegativeBenignCase {
            case_id: "nan_count_zero",
            stream: LogStream::Stdout,
            payload: "nan_count: 0",
        },
        NegativeBenignCase {
            case_id: "warning_deprecated_api",
            stream: LogStream::Stderr,
            payload: "WARNING deprecated api will be removed in v2.0",
        },
        NegativeBenignCase {
            case_id: "info_downloaded_checkpoint",
            stream: LogStream::Stdout,
            payload: "INFO downloaded 100% of checkpoint weights cleanly",
        },
        NegativeBenignCase {
            case_id: "c23_apt_metric_like_e_colon",
            stream: LogStream::Stdout,
            payload: "E: 0.42",
        },
        NegativeBenignCase {
            case_id: "c23_non_fatal_colon",
            stream: LogStream::Stdout,
            payload: "non-fatal: ok",
        },
        NegativeBenignCase {
            case_id: "c23_handled_enoent_prose",
            stream: LogStream::Stderr,
            payload: "handled no such file or directory gracefully",
        },
        NegativeBenignCase {
            case_id: "c24_latex_bang_ready_to_train",
            stream: LogStream::Stdout,
            payload: "! ready to train",
        },
        NegativeBenignCase {
            case_id: "c24_zero_killed_processes_and_aborted_jobs",
            stream: LogStream::Stderr,
            payload: "0 killed processes, 0 aborted jobs",
        },
        NegativeBenignCase {
            case_id: "c25_multitask_aborted_trials_antifp",
            stream: LogStream::Stdout,
            payload: "INFO multitask eval: 42 aborted trials skipped, acc=0.88",
        },
        NegativeBenignCase {
            case_id: "c25_subtask_killed_workers_antifp",
            stream: LogStream::Stdout,
            payload: "INFO subtask runner: 3 killed workers cleaned up",
        },
        NegativeBenignCase {
            case_id: "c25_rust_cargo_test_result_ok",
            stream: LogStream::Stdout,
            payload: "test result: ok. 12 passed; 0 failed",
        },
        NegativeBenignCase {
            case_id: "c26_zero_distributions_antifp",
            stream: LogStream::Stdout,
            payload: "0 distributions found in local cache",
        },
        NegativeBenignCase {
            case_id: "c26_free_memory_antifp",
            stream: LogStream::Stdout,
            payload: "free memory: 24 GB available on GPU 0",
        },
        NegativeBenignCase {
            case_id: "c26_solution_found_antifp",
            stream: LogStream::Stdout,
            payload: "solution found in 14 iterations",
        },
        NegativeBenignCase {
            case_id: "c26_malloc_stats_ok_antifp",
            stream: LogStream::Stdout,
            payload: "malloc stats ok: 128 MB active",
        },
        NegativeBenignCase {
            case_id: "c28_slurmstepd_info_started_antifp",
            stream: LogStream::Stdout,
            payload: "slurmstepd: info: job step 98123.0 started",
        },
        NegativeBenignCase {
            case_id: "c28_preemption_policy_antifp",
            stream: LogStream::Stdout,
            payload: "preemption policy configured",
        },
        NegativeBenignCase {
            case_id: "c28_node_failure_monitor_antifp",
            stream: LogStream::Stdout,
            payload: "node failure monitor ready",
        },
        NegativeBenignCase {
            case_id: "c28_onnxruntime_info_ready_antifp",
            stream: LogStream::Stdout,
            payload: "[I:onnxruntime:Default] session ready",
        },
        NegativeBenignCase {
            case_id: "c28_npm_error_count_zero_antifp",
            stream: LogStream::Stdout,
            payload: "npm error_count=0",
        },
        NegativeBenignCase {
            case_id: "c28_name_resolution_cached_antifp",
            stream: LogStream::Stdout,
            payload: "name resolution cached",
        },
        NegativeBenignCase {
            case_id: "c28_read_only_mode_enabled_antifp",
            stream: LogStream::Stdout,
            payload: "read-only mode enabled",
        },
        NegativeBenignCase {
            case_id: "c29_zero_open_files_antifp",
            stream: LogStream::Stdout,
            payload: "0 open files",
        },
        NegativeBenignCase {
            case_id: "c29_instruction_count_antifp",
            stream: LogStream::Stdout,
            payload: "instruction count: 42",
        },
        NegativeBenignCase {
            case_id: "c29_peer_connected_antifp",
            stream: LogStream::Stdout,
            payload: "peer connected",
        },
        NegativeBenignCase {
            case_id: "c29_allocated_memory_antifp",
            stream: LogStream::Stdout,
            payload: "allocated memory: 12 GB",
        },
        NegativeBenignCase {
            case_id: "c30_glibcxx_available_antifp",
            stream: LogStream::Stdout,
            payload: "GLIBCXX_3.4.30 available",
        },
        NegativeBenignCase {
            case_id: "c30_zero_undefined_symbols_antifp",
            stream: LogStream::Stdout,
            payload: "0 undefined symbols",
        },
        NegativeBenignCase {
            case_id: "c30_memory_access_latency_antifp",
            stream: LogStream::Stdout,
            payload: "memory access latency: 12ns",
        },
        NegativeBenignCase {
            case_id: "c30_catching_system_exit_antifp",
            stream: LogStream::Stdout,
            payload: "catching SystemExit cleanly in test harness",
        },
        NegativeBenignCase {
            case_id: "c30_system_exit_handler_antifp",
            stream: LogStream::Stdout,
            payload: "SystemExitHandler initialized",
        },
        NegativeBenignCase {
            case_id: "c31_nccl_info_init_options_antifp",
            stream: LogStream::Stderr,
            payload: "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL initialization options: size: 8",
        },
        NegativeBenignCase {
            case_id: "c31_nvidia_driver_version_antifp",
            stream: LogStream::Stdout,
            payload: "nvidia driver version: 550.54",
        },
        NegativeBenignCase {
            case_id: "c31_gated_attention_layer_antifp",
            stream: LogStream::Stdout,
            payload: "gated attention layer",
        },
        NegativeBenignCase {
            case_id: "c31_zero_requests_antifp",
            stream: LogStream::Stdout,
            payload: "0 requests",
        },
        NegativeBenignCase {
            case_id: "c31_catching_keyboard_interrupt_antifp",
            stream: LogStream::Stdout,
            payload: "catching KeyboardInterrupt cleanly",
        },
        NegativeBenignCase {
            case_id: "c31_keyboard_interrupt_handler_antifp",
            stream: LogStream::Stdout,
            payload: "KeyboardInterruptHandler ready",
        },
    ]
}

#[test]
fn l1_diagnostic_and_summary_fatal_parity_across_all_families() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("fatal_parity")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let positives = positive_fatal_corpus();
    assert!(
        positives.len() >= 30,
        "expected >= 30 positive fatal cases, got {}",
        positives.len()
    );

    for (idx, case) in positives.iter().enumerate() {
        let raw = build_padded_fatal_chunk(case.fatal_payload);
        let processed = processor.process_chunk(case.stream, raw.as_bytes());
        assert!(
            processed.has_fatal_trace,
            "DeterministicLogProcessor missed fatal case '{}'",
            case.case_id
        );
        assert!(
            processed.compacted_line_count >= 45,
            "case '{}' unexpectedly folded teardown lines: compacted_line_count={}",
            case.case_id,
            processed.compacted_line_count
        );

        let exp_id = register_experiment(
            &store,
            &format!("exp_pos_{idx:02}"),
            case.case_id,
            1_000 + i64::try_from(idx).unwrap_or(0),
        )?;
        persist_processed_chunk(
            &store,
            &exp_id,
            1,
            2_000 + i64::try_from(idx).unwrap_or(0),
            &processed,
        )?;

        let envelope = worker.query_log_and_metrics(
            RequestId::new(format!("req_pos_{idx:02}"))?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(
            envelope.status,
            EnvelopeStatus::Ok,
            "summary query failed for case '{}'",
            case.case_id
        );
        let summary = envelope
            .data
            .ok_or_else(|| format!("missing summary data for case '{}'", case.case_id))?;
        assert!(
            summary.compression.has_fatal_trace,
            "summary.compression.has_fatal_trace was false for case '{}'",
            case.case_id
        );
        for &sentinel in case.expected_sentinels {
            let preserved = summary
                .log_lines
                .iter()
                .any(|line| line.text.contains(sentinel));
            assert!(
                preserved,
                "split-brain drift on case '{}': expected sentinel {:?} in summary.log_lines={:?}",
                case.case_id, sentinel, summary.log_lines
            );
        }
    }

    let negatives = negative_benign_corpus();
    assert!(
        negatives.len() >= 10,
        "expected >= 10 negative anti-FP cases, got {}",
        negatives.len()
    );

    for (idx, case) in negatives.iter().enumerate() {
        let raw = build_padded_negative_chunk(case.payload);
        let processed = processor.process_chunk(case.stream, raw.as_bytes());
        assert!(
            !processed.has_fatal_trace,
            "DeterministicLogProcessor false-positived benign case '{}': {:?}",
            case.case_id, case.payload
        );
        assert!(
            processed.compacted_line_count >= 36,
            "benign case '{}' unexpectedly folded teardown lines: compacted_line_count={}",
            case.case_id,
            processed.compacted_line_count
        );

        let exp_id = register_experiment(
            &store,
            &format!("exp_neg_{idx:02}"),
            case.case_id,
            5_000 + i64::try_from(idx).unwrap_or(0),
        )?;
        persist_processed_chunk(
            &store,
            &exp_id,
            1,
            6_000 + i64::try_from(idx).unwrap_or(0),
            &processed,
        )?;

        let envelope = worker.query_log_and_metrics(
            RequestId::new(format!("req_neg_{idx:02}"))?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(envelope.status, EnvelopeStatus::Ok);
        let summary = envelope
            .data
            .ok_or_else(|| format!("missing summary data for benign case '{}'", case.case_id))?;
        assert!(
            !summary.compression.has_fatal_trace,
            "summary.compression.has_fatal_trace false-positived benign case '{}'",
            case.case_id
        );
        assert!(
            summary
                .log_lines
                .iter()
                .all(|line| !line.text.contains(case.payload)),
            "summary.rs promoted benign case '{}' as fatal ahead of teardown lines: {:?}",
            case.case_id,
            summary.log_lines
        );
    }

    Ok(())
}

#[test]
fn l1_diagnostic_and_summary_linear_time_on_adversarial_inputs() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("adversarial_linear")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let adversarial_cases: [(&str, String, bool); 6] = [
        ("repeated_assertion", "assertion ".repeat(4096), false),
        ("repeated_colon_error_colon", ": error:".repeat(2048), false),
        ("repeated_colon_error", ": error".repeat(2048), true),
        ("repeated_file_prefix", "  File \"".repeat(512), false),
        (
            "repeated_info_aborted",
            format!("INFO {}", "1 aborted ".repeat(2048)),
            false,
        ),
        (
            "repeated_info_killed",
            format!("INFO {}", "1 killed ".repeat(4096)),
            false,
        ),
    ];

    let started = Instant::now();
    for (idx, (case_id, payload, expected_fatal)) in adversarial_cases.iter().enumerate() {
        let processed = processor.process_chunk(LogStream::Stderr, payload.as_bytes());
        assert_eq!(
            processed.has_fatal_trace, *expected_fatal,
            "unexpected has_fatal_trace on adversarial input '{case_id}'"
        );

        let exp_id = register_experiment(
            &store,
            &format!("exp_adv_{idx:02}"),
            case_id,
            10_000 + i64::try_from(idx).unwrap_or(0),
        )?;
        persist_processed_chunk(
            &store,
            &exp_id,
            1,
            11_000 + i64::try_from(idx).unwrap_or(0),
            &processed,
        )?;

        let envelope = worker.query_log_and_metrics(
            RequestId::new(format!("req_adv_{idx:02}"))?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(
            envelope.status,
            EnvelopeStatus::Ok,
            "summary failed on adversarial input '{case_id}'"
        );
        let summary = envelope
            .data
            .ok_or_else(|| format!("missing summary data for adversarial input '{case_id}'"))?;
        assert_eq!(
            summary.compression.has_fatal_trace, processed.has_fatal_trace,
            "summary/diagnostic parity mismatch on adversarial input '{case_id}'"
        );
    }

    let elapsed = started.elapsed();
    eprintln!(
        "cross_crate_parity_lock_adversarial_elapsed_ms={}",
        elapsed.as_millis()
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "adversarial inputs exceeded linear-time budget: elapsed={}ms",
        elapsed.as_millis()
    );

    Ok(())
}

#[test]
fn sqlite_store_and_worker_search_and_metrics_e2e_parity() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("search_metrics_e2e")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;

    let cpp_exp = register_experiment(&store, "exp_e2e_cpp", "cpp_symbol_search", 20_000)?;
    for i in 1..=15u64 {
        let line = format!("build step {i}: gcc -c src/module_{i}.c -o build/module_{i}.o");
        persist_raw_chunk(
            &store,
            &cpp_exp,
            LogStream::Stdout,
            i,
            20_000 + i64::try_from(i).unwrap_or(0),
            &line,
            false,
        )?;
    }
    persist_raw_chunk(
        &store,
        &cpp_exp,
        LogStream::Stderr,
        16,
        20_016,
        "fatal: C++ ABI mismatch (_GLIBCXX_USE_CXX11_ABI=0) REAL_CPP_SENTINEL",
        true,
    )?;

    let cpp_env = worker.query_log_and_metrics(
        RequestId::new("req_e2e_cpp")?,
        LogAndMetricsInput {
            exp_id: cpp_exp,
            mode: LogQueryMode::Search,
            query: Some("C++".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(5),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(cpp_env.status, EnvelopeStatus::Ok);
    let cpp_data = cpp_env.data.ok_or("missing C++ search data")?;
    assert!(
        cpp_data
            .log_lines
            .iter()
            .any(|line| line.text.contains("REAL_CPP_SENTINEL")),
        "expected REAL_CPP_SENTINEL in C++ search results: {:?}",
        cpp_data.log_lines
    );
    assert!(
        cpp_data
            .log_lines
            .iter()
            .all(|line| !line.text.contains("gcc -c")),
        "unexpected gcc -c false positive in C++ search results: {:?}",
        cpp_data.log_lines
    );

    let phrase_exp = register_experiment(&store, "exp_e2e_phrase", "quoted_phrase_search", 21_000)?;
    let phrase_chunk = concat!(
        "INFO startup header line 0\n",
        "INFO unrelated CUDA memory note out of order\n",
        "INFO middle separator line 1\n",
        "RuntimeError: CUDA out of memory. Tried to allocate 4.00 GiB\n",
        "INFO middle separator line 3",
    );
    persist_raw_chunk(
        &store,
        &phrase_exp,
        LogStream::Stderr,
        1,
        21_001,
        phrase_chunk,
        true,
    )?;

    let phrase_env = worker.query_log_and_metrics(
        RequestId::new("req_e2e_phrase")?,
        LogAndMetricsInput {
            exp_id: phrase_exp,
            mode: LogQueryMode::Search,
            query: Some("\"CUDA out of memory\"".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(10),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(phrase_env.status, EnvelopeStatus::Ok);
    let phrase_data = phrase_env.data.ok_or("missing quoted phrase search data")?;
    let first_phrase_line = phrase_data
        .log_lines
        .first()
        .ok_or("expected non-empty quoted phrase search results")?;
    assert!(
        first_phrase_line
            .text
            .contains("RuntimeError: CUDA out of memory"),
        "expected first search hit to contain exact CUDA out of memory line, got: {:?}",
        first_phrase_line
    );
    assert!(
        phrase_data
            .log_lines
            .iter()
            .all(|line| !line.text.contains("out of order")),
        "unexpected out-of-order match in quoted phrase search: {:?}",
        phrase_data.log_lines
    );

    let dual_exp = register_experiment(&store, "exp_e2e_dual_seq0", "dual_stream_seq0", 22_000)?;
    persist_raw_chunk(
        &store,
        &dual_exp,
        LogStream::Stdout,
        0,
        22_001,
        "stdout_seq0_marker torch.cuda.OutOfMemoryError: allocation failed",
        true,
    )?;
    persist_raw_chunk(
        &store,
        &dual_exp,
        LogStream::Stderr,
        0,
        22_002,
        "stderr_seq0_marker torch.cuda.OutOfMemoryError: allocation failed",
        true,
    )?;

    let dual_env = worker.query_log_and_metrics(
        RequestId::new("req_e2e_dual_seq0")?,
        LogAndMetricsInput {
            exp_id: dual_exp,
            mode: LogQueryMode::Search,
            query: Some("OutOfMemoryError".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(10),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(dual_env.status, EnvelopeStatus::Ok);
    let dual_data = dual_env.data.ok_or("missing dual-stream search data")?;
    assert!(
        dual_data.log_lines.iter().any(|line| line.seq == 0
            && line.stream == LogStream::Stdout
            && line.text.contains("stdout_seq0_marker")),
        "missing stdout seq=0 OutOfMemoryError hit: {:?}",
        dual_data.log_lines
    );
    assert!(
        dual_data.log_lines.iter().any(|line| line.seq == 0
            && line.stream == LogStream::Stderr
            && line.text.contains("stderr_seq0_marker")),
        "missing stderr seq=0 OutOfMemoryError hit: {:?}",
        dual_data.log_lines
    );

    let metrics_exp =
        register_experiment(&store, "exp_e2e_metrics", "case_trimmed_metrics", 23_000)?;
    let recorded = vec![
        ExtractedMetric::from_f64("train/loss", Some(100), Some(1), 0.312, None, false),
        ExtractedMetric::from_f64(
            "val/acc@1",
            Some(100),
            Some(1),
            89.4,
            Some("%".to_owned()),
            false,
        ),
        ExtractedMetric::from_f64("train/lr", Some(100), Some(1), 1e-4, None, false),
    ];
    store.record_metrics(&metrics_exp, 1, 23_001, &recorded)?;

    let filter_names = vec![
        "  Train/Loss ".to_owned(),
        "  ".to_owned(),
        " Val/Acc@1 ".to_owned(),
    ];

    let store_metrics = store.query_metrics(&MetricQuery {
        exp_id: metrics_exp.clone(),
        names: Some(filter_names.clone()),
        limit: 20,
    })?;
    assert_eq!(
        store_metrics.len(),
        2,
        "expected exactly 2 filtered store metrics, got: {:?}",
        store_metrics
    );
    let store_loss = store_metrics
        .iter()
        .find(|m| m.name == "train/loss")
        .ok_or("missing train/loss from store.query_metrics")?;
    assert!((store_loss.value_f64.ok_or("missing loss value")? - 0.312).abs() <= 1e-6);
    let store_acc = store_metrics
        .iter()
        .find(|m| m.name == "val/acc@1")
        .ok_or("missing val/acc@1 from store.query_metrics")?;
    assert!((store_acc.value_f64.ok_or("missing acc value")? - 89.4).abs() <= 1e-6);

    let worker_metrics_env = worker.query_log_and_metrics(
        RequestId::new("req_e2e_metrics")?,
        LogAndMetricsInput {
            exp_id: metrics_exp,
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: Some(filter_names),
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(worker_metrics_env.status, EnvelopeStatus::Ok);
    let worker_metrics_data = worker_metrics_env
        .data
        .ok_or("missing worker metrics data")?;
    assert_eq!(
        worker_metrics_data.metrics.len(),
        2,
        "expected exactly 2 filtered worker metrics, got: {:?}",
        worker_metrics_data.metrics
    );
    assert!(
        worker_metrics_data
            .metrics
            .iter()
            .any(|m| m.name == "train/loss"
                && m.value_f64.is_some_and(|v| (v - 0.312).abs() <= 1e-6))
    );
    assert!(
        worker_metrics_data
            .metrics
            .iter()
            .any(|m| m.name == "val/acc@1"
                && m.value_f64.is_some_and(|v| (v - 89.4).abs() <= 1e-6))
    );

    Ok(())
}

#[test]
fn sqlite_and_worker_dual_stream_shared_seq_cursor_pagination_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("dual_stream_shared_seq_cursor")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;

    let exp_id = register_experiment(
        &store,
        "exp_dual_shared_seq_cursor",
        "dual_stream_shared_seq_cursor",
        30_000,
    )?;

    let seeded: [(LogStream, u64, &str); 5] = [
        (LogStream::Stdout, 0, "SHARED_SEQ_TOKEN out_seq_0"),
        (LogStream::Stderr, 0, "SHARED_SEQ_TOKEN err_seq_0"),
        (LogStream::Stdout, 1, "SHARED_SEQ_TOKEN out_seq_1"),
        (LogStream::Stderr, 1, "SHARED_SEQ_TOKEN err_seq_1"),
        (LogStream::Stdout, 2, "SHARED_SEQ_TOKEN out_seq_2"),
    ];

    let mut chunk_ids = Vec::with_capacity(seeded.len());
    for (idx, (stream, seq, line)) in seeded.iter().enumerate() {
        let content = format!("{line}\n");
        let rec = store.append_log_chunk(&NewLogChunk {
            exp_id: exp_id.clone(),
            stream: *stream,
            seq: *seq,
            raw_bytes: content.len(),
            compacted_bytes: content.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: content,
            artifact_ref: None,
            created_at_ms: 30_001 + i64::try_from(idx)?,
        })?;
        chunk_ids.push(rec.chunk_id);
    }
    assert!(
        chunk_ids.windows(2).all(|pair| pair[0] < pair[1]),
        "expected monotonically increasing SQLite chunk_ids, got: {chunk_ids:?}"
    );

    let expected_search: Vec<(u64, LogStream, String)> = seeded
        .iter()
        .map(|(stream, seq, line)| (*seq, *stream, (*line).to_owned()))
        .collect();
    let expected_tail: Vec<(u64, LogStream, String)> = seeded[2..]
        .iter()
        .map(|(stream, seq, line)| (*seq, *stream, (*line).to_owned()))
        .collect();

    for (limit, expected_cursors) in [
        (
            1u32,
            vec![
                Some(format!("seq:0:{}", chunk_ids[0])),
                Some("seq:0".to_owned()),
                Some(format!("seq:1:{}", chunk_ids[2])),
                Some("seq:1".to_owned()),
                None,
            ],
        ),
        (
            2u32,
            vec![Some("seq:0".to_owned()), Some("seq:1".to_owned()), None],
        ),
    ] {
        let mut cursor: Option<String> = None;
        let mut seen = Vec::new();
        let mut emitted_cursors = Vec::new();
        for page_idx in 0..10usize {
            let bounded = worker.query_log_and_metrics_json(
                RequestId::new(format!("req_l2_search_l{limit}_p{page_idx}"))?,
                LogAndMetricsInput {
                    exp_id: exp_id.clone(),
                    mode: LogQueryMode::Search,
                    query: Some("SHARED_SEQ_TOKEN".to_owned()),
                    stream: None,
                    metric_names: None,
                    cursor: cursor.clone(),
                    limit: Some(limit),
                    compare_exp_ids: None,
                    external_runs: None,
                },
            );
            assert!(
                bounded.len() <= MAX_ENVELOPE_BYTES,
                "search response exceeded {MAX_ENVELOPE_BYTES} B: {} B",
                bounded.len()
            );
            let parsed: ResponseEnvelope<LogAndMetricsData> =
                serde_json::from_str(bounded.as_str())?;
            assert_eq!(parsed.status, EnvelopeStatus::Ok);
            assert!(!parsed.truncated);
            let data = parsed
                .data
                .ok_or("missing dual-stream search page data in L2 parity lock")?;
            for line in data.log_lines {
                seen.push((line.seq, line.stream, line.text));
            }
            let next_cursor = parsed.truncation_meta.and_then(|meta| meta.next_cursor);
            emitted_cursors.push(next_cursor.clone());
            if next_cursor.is_none() {
                break;
            }
            cursor = next_cursor;
        }
        assert_eq!(
            seen, expected_search,
            "search pagination at limit={limit} lost or duplicated chunks"
        );
        assert_eq!(
            emitted_cursors, expected_cursors,
            "unexpected cursor sequence for search pagination at limit={limit}"
        );
    }

    let mut tail_cursor = Some("seq:0".to_owned());
    let mut tail_seen = Vec::new();
    let mut tail_emitted_cursors = Vec::new();
    for page_idx in 0..10usize {
        let bounded = worker.query_log_and_metrics_json(
            RequestId::new(format!("req_l2_tail_l1_p{page_idx}"))?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Tail,
                query: None,
                stream: None,
                metric_names: None,
                cursor: tail_cursor.clone(),
                limit: Some(1),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(
            bounded.len() <= MAX_ENVELOPE_BYTES,
            "tail response exceeded {MAX_ENVELOPE_BYTES} B: {} B",
            bounded.len()
        );
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        assert!(!parsed.truncated);
        let data = parsed
            .data
            .ok_or("missing dual-stream tail page data in L2 parity lock")?;
        for line in data.log_lines {
            tail_seen.push((line.seq, line.stream, line.text));
        }
        let next_cursor = parsed.truncation_meta.and_then(|meta| meta.next_cursor);
        tail_emitted_cursors.push(next_cursor.clone());
        if next_cursor.is_none() {
            break;
        }
        tail_cursor = next_cursor;
    }
    assert_eq!(
        tail_seen, expected_tail,
        "tail pagination from seq:0 at limit=1 lost or duplicated chunks"
    );
    assert_eq!(
        tail_emitted_cursors,
        vec![
            Some(format!("seq:1:{}", chunk_ids[2])),
            Some("seq:1".to_owned()),
            None,
        ],
        "unexpected cursor sequence for tail pagination from seq:0 at limit=1"
    );

    Ok(())
}

#[test]
fn l2_runtime_chatter_compaction_and_optuna_regression_lock() -> Result<(), Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let nccl_info_msgs = [
        "Using network IB",
        "Bootstrap : Using eth0:10.0.0.1<0>",
        "NET/Plugin : No plugin found (libnccl-net.so), using internal implementation",
        "NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_1:1/IB [RO]; OOB eth0:10.0.0.1<0>",
        "comm 0x55a1 rank 0 nranks 8 cudaDev 0 nvmlDev 0 busId 10000 commId 0x9ab1 - Init START",
        "Setting affinity for GPU 0 to ffff,0000ffff",
        "Channel 00/16 : 0 1 2 3 4 5 6 7",
        "Trees [0] 1/-1/-1->0->-1 [1] 1/-1/-1->0->-1",
        "Connected all rings across 8 GPUs on node gpu01",
        "Connected all trees across 8 GPUs on node gpu01",
        "threadThresholds 8/8/64 | 64/8/64 | 512 | 512",
        "512 coll channels, 512 p2p channels, 32 p2p channels per peer",
        "comm 0x55a1 rank 0 nranks 8 cudaDev 0 busId 10000 - Init COMPLETE",
    ];
    let tf_xla_info_lines = [
        "I0412 12:00:00.123456 1234 pjrt_client.cc:42] TfrtGpuClient created with 8 devices",
        "2026-12-31 12:00:00.123456: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on.",
        "2026-12-31 12:00:00.134567: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized with AVX2",
        "2026-12-31 12:00:00.201111: I external/local_xla/xla/stream_executor/cuda/cuda_executor.cc:901] successful NUMA node read from SysFS had negative value (-1)",
        "2026-12-31 12:00:00.234567: I external/local_xla/xla/service/service.cc:168] XLA service 0x7f8a1234 initialized for platform CUDA",
        "2026-12-31 12:00:00.312345: I external/local_xla/xla/service/service.cc:176]   StreamExecutor device (0): NVIDIA A100-SXM4-80GB",
        "2026-12-31 12:00:00.356789: I tensorflow/compiler/mlir/mlir_graph_optimization_pass.cc:388] MLIR V1 optimization pass is not enabled",
        "I0412 12:00:00.133456 1234 xla_bridge.py:867] Unable to initialize backend 'rocm': NOT_FOUND",
        "I0412 12:00:00.143456 1234 xla_bridge.py:867] Unable to initialize backend 'tpu': INTERNAL",
    ];
    let wandb_boilerplate_lines = [
        "wandb: Tracking run with wandb version 0.17.5",
        "wandb: Currently logged in as: researcher (ml-lab). Use `wandb login --relogin` to force relogin",
        "wandb: Run data is saved locally in /workspace/wandb/run-20261231_120000-abc123",
        "wandb: Run `wandb offline` to turn off syncing.",
        "wandb: Syncing run exp-llama3-lora-seed42",
        "wandb: View project at https://wandb.ai/ml-lab/paper-repro",
        "wandb: View run at https://wandb.ai/ml-lab/paper-repro/runs/abc123",
        "wandb: Waiting for W&B process to finish... (success).",
        "wandb: Synced 5 W&B file(s), 0 media file(s), 0 artifact file(s) and 0 other file(s)",
        "wandb: Find logs at: ./wandb/run-20261231_120000-abc123/logs",
    ];

    let mut raw = String::new();
    for (idx, msg) in nccl_info_msgs.iter().enumerate() {
        let _ = writeln!(raw, "gpu01:12345:12345 [{}] NCCL INFO {msg}", idx % 8);
    }
    for line in tf_xla_info_lines {
        let _ = writeln!(raw, "{line}");
    }
    for line in wandb_boilerplate_lines {
        let _ = writeln!(raw, "{line}");
    }
    raw.push_str("wandb: Run summary:\n");
    raw.push_str("wandb: val/acc 0.9185\n");
    raw.push_str(
        "[I 2026-12-31 12:00:00,123] Trial 14 finished with value: 0.9142 and parameters: {'lr': 0.001, 'wd': 0.01}. Best is trial 12 with value: 0.9275.\n",
    );
    raw.push_str("gpu01:12345:12345 [0] NCCL WARN Call to connect returned Connection refused\n");
    raw.push_str("gpu01:12345:12345 [0] NCCL ERROR unhandled cuda error\n");

    let processed = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(processed.has_fatal_trace);
    assert!(
        processed.compacted_bytes * 5 <= processed.raw_bytes,
        "expected >= 80% compaction (compacted_bytes * 5 <= raw_bytes), got compacted={} raw={}",
        processed.compacted_bytes,
        processed.raw_bytes
    );
    assert!(
        processed.compacted_text.contains(
            "gpu01:12345:12345 [0] NCCL WARN Call to connect returned Connection refused"
        ),
        "expected NCCL WARN to be preserved in compacted_text: {}",
        processed.compacted_text
    );
    assert!(
        processed
            .compacted_text
            .contains("gpu01:12345:12345 [0] NCCL ERROR unhandled cuda error"),
        "expected NCCL ERROR to be preserved in compacted_text: {}",
        processed.compacted_text
    );

    let val_acc = processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val/acc")
        .ok_or("missing val/acc metric")?;
    assert!(
        (val_acc.value_f64.ok_or("missing val/acc value")? - 0.9185).abs() <= 1e-6,
        "unexpected val/acc value: {val_acc:?}"
    );

    let trial_value = processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "trial_value" && m.step == Some(14))
        .ok_or("missing trial_value at step 14")?;
    assert!(
        (trial_value.value_f64.ok_or("missing trial_value")? - 0.9142).abs() <= 1e-6,
        "unexpected trial_value: {trial_value:?}"
    );

    let best_value = processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "best_value" && m.step == Some(14))
        .ok_or("missing best_value at step 14")?;
    assert!(
        (best_value.value_f64.ok_or("missing best_value")? - 0.9275).abs() <= 1e-6,
        "unexpected best_value: {best_value:?}"
    );

    for forbidden in ["lr", "wd"] {
        assert!(
            !processed
                .extracted_metrics
                .iter()
                .any(|m| m.name == forbidden),
            "unexpected Optuna hyperparameter hijack metric '{forbidden}': {:?}",
            processed.extracted_metrics
        );
    }

    Ok(())
}

fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol
}

fn run_async<F: Future>(future: F) -> Result<F::Output, Box<dyn Error>> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    Ok(rt.block_on(future))
}

#[cfg(unix)]
fn write_executable_script(path: &Path, content: &str) -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::PermissionsExt;

    std::fs::write(path, content)?;
    let mut perms = std::fs::metadata(path)?.permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms)?;
    Ok(())
}

#[cfg(not(unix))]
fn write_executable_script(path: &Path, content: &str) -> Result<(), Box<dyn Error>> {
    std::fs::write(path, content)?;
    Ok(())
}

fn create_fake_manusift_script(
    dir: &Path,
    name: &str,
    response_fixture: &Path,
) -> Result<PathBuf, Box<dyn Error>> {
    #[cfg(windows)]
    let path = dir.join(format!("{name}.cmd"));
    #[cfg(not(windows))]
    let path = dir.join(name);

    #[cfg(windows)]
    let content = format!(
        "@echo off\r\nset \"RESP_FILE=\"\r\n:loop\r\nif \"%~1\"==\"\" goto done\r\nif \"%~1\"==\"--response\" (\r\n  set \"RESP_FILE=%~2\"\r\n)\r\nshift\r\ngoto loop\r\n:done\r\nif not \"%RESP_FILE%\"==\"\" copy /y \"{}\" \"%RESP_FILE%\" >nul\r\nexit /b 0\r\n",
        response_fixture.to_string_lossy()
    );
    #[cfg(not(windows))]
    let content = format!(
        "#!/bin/sh\nresp=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--response\" ]; then\n    shift\n    resp=\"$1\"\n  fi\n  shift\ndone\nif [ -n \"$resp\" ]; then\n  cp \"{}\" \"$resp\"\nfi\nexit 0\n",
        response_fixture.to_string_lossy()
    );

    write_executable_script(&path, &content)?;
    Ok(path)
}

#[test]
fn l2_cycle23_inductor_hf_pip_compaction_and_notice_antifp_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c23_inductor_hf_pip")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let mut raw = String::new();
    for i in 0..15u32 {
        let _ = writeln!(raw, "AUTOTUNE mm({}x768, 768x3072)", i + 1);
        let _ = writeln!(raw, "  triton_mm_{i} 0.04{i:02} ms 100.0%");
        let _ = writeln!(raw, "  cublas_mm_{i} 0.05{i:02} ms 79.2%");
    }
    let hf_pip_lines = [
        "Some weights of LlamaForCausalLM were not initialized from the model checkpoint at meta-llama/Llama-3-8B and are newly initialized: ['lm_head.weight']",
        "You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.",
        "Special tokens have been added in the vocabulary, make sure the associated word embeddings are fine-tuned or trained.",
        "All model checkpoint weights were used when initializing BertModel.",
        "WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager.",
        "[notice] A new release of pip is available: 24.0 -> 24.3.1",
        "[notice] To update, run: pip install --upgrade pip",
    ];
    for _ in 0..3 {
        for line in hf_pip_lines {
            let _ = writeln!(raw, "{line}");
        }
    }
    raw.push_str("val_loss=0.3412, val_acc=91.20%\n");
    raw.push_str("RuntimeError: cycle23_inductor_hf_pip_sentinel\n");

    let processed = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        processed.raw_bytes as u64,
        processed.compacted_bytes as u64,
        processed.has_fatal_trace,
    );

    assert!(processed.has_fatal_trace);
    assert!(
        processed.compacted_bytes * 5 <= processed.raw_bytes && stats.compression_ratio >= 0.80,
        "expected >= 80% compaction for Inductor/HF/pip log, got ratio={:.4} ({} -> {})",
        stats.compression_ratio,
        processed.raw_bytes,
        processed.compacted_bytes
    );
    assert!(
        processed
            .compacted_text
            .contains("RuntimeError: cycle23_inductor_hf_pip_sentinel"),
        "expected RuntimeError preserved in compacted_text: {}",
        processed.compacted_text
    );
    assert!(
        !processed
            .extracted_metrics
            .iter()
            .any(|m| m.name == "available"),
        "unexpected bogus 'available' metric from pip [notice] line: {:?}",
        processed.extracted_metrics
    );

    let val_loss = processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_loss")
        .ok_or("missing val_loss metric")?;
    assert!(approx_eq(
        val_loss.value_f64.ok_or("missing val_loss value")?,
        0.3412,
        1e-6
    ));
    let val_acc = processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc")
        .ok_or("missing val_acc metric")?;
    assert_eq!(val_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        val_acc.value_f64.ok_or("missing val_acc value")?,
        91.20,
        1e-6
    ));

    let exp_id = register_experiment(&store, "exp_c23_compact", "c23_inductor_hf_pip", 40_000)?;
    persist_processed_chunk(&store, &exp_id, 1, 40_001, &processed)?;
    store.record_metrics(&exp_id, 1, 40_001, &processed.extracted_metrics)?;

    let bounded = worker.query_log_and_metrics_json(
        RequestId::new("req_c23_compact_summary")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded.len() <= MAX_ENVELOPE_BYTES,
        "summary response exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded.len()
    );
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    let data = parsed.data.ok_or("missing Cycle 23 summary data")?;
    assert!(data.compression.has_fatal_trace);
    assert!(
        data.log_lines.iter().any(|line| line
            .text
            .contains("RuntimeError: cycle23_inductor_hf_pip_sentinel")),
        "RuntimeError missing from summary.log_lines: {:?}",
        data.log_lines
    );
    assert!(
        data.metrics.iter().any(
            |m| m.name == "val_loss" && m.value_f64.is_some_and(|v| approx_eq(v, 0.3412, 1e-6))
        )
    );
    assert!(data.metrics.iter().any(|m| {
        m.name == "val_acc"
            && m.unit.as_deref() == Some("%")
            && m.value_f64.is_some_and(|v| approx_eq(v, 91.20, 1e-6))
    }));
    assert!(!data.metrics.iter().any(|m| m.name == "available"));

    Ok(())
}

#[test]
fn l2_cycle24_epoch_bracket_coords_notebook_rollup_and_ssh_traversal_lock()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c24_contracts")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let epoch_raw = concat!(
        "Epoch 3 [100/500]: loss=0.4123 (0.4510) | acc1=78.40% (76.20%)\n",
        "Epoch 4/10 [250/500]: val_loss=0.3105 | val_acc=84.10%\n",
    );
    let epoch_processed = processor.process_chunk(LogStream::Stdout, epoch_raw.as_bytes());
    assert!(!epoch_processed.has_fatal_trace);

    let loss = epoch_processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss" && m.epoch == Some(3) && m.step == Some(100))
        .ok_or("missing Epoch 3 [100/500] loss")?;
    assert!(approx_eq(
        loss.value_f64.ok_or("missing loss")?,
        0.4123,
        1e-6
    ));

    let acc1 = epoch_processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "acc1" && m.epoch == Some(3) && m.step == Some(100))
        .ok_or("missing Epoch 3 [100/500] acc1")?;
    assert_eq!(acc1.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        acc1.value_f64.ok_or("missing acc1")?,
        78.40,
        1e-6
    ));

    let val_loss = epoch_processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_loss" && m.epoch == Some(4) && m.step == Some(250))
        .ok_or("missing Epoch 4/10 [250/500] val_loss")?;
    assert!(approx_eq(
        val_loss.value_f64.ok_or("missing val_loss")?,
        0.3105,
        1e-6
    ));

    let val_acc = epoch_processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_acc" && m.epoch == Some(4) && m.step == Some(250))
        .ok_or("missing Epoch 4/10 [250/500] val_acc")?;
    assert_eq!(val_acc.unit.as_deref(), Some("%"));
    assert!(approx_eq(
        val_acc.value_f64.ok_or("missing val_acc")?,
        84.10,
        1e-6
    ));

    let epoch_exp = register_experiment(&store, "exp_c24_epoch", "c24_epoch_bracket", 50_000)?;
    store.record_metrics(&epoch_exp, 1, 50_001, &epoch_processed.extracted_metrics)?;
    let metrics_env = worker.query_log_and_metrics(
        RequestId::new("req_c24_epoch_metrics")?,
        LogAndMetricsInput {
            exp_id: epoch_exp,
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(metrics_env.status, EnvelopeStatus::Ok);
    let metrics_data = metrics_env.data.ok_or("missing Cycle 24 metrics data")?;
    assert!(
        metrics_data
            .metrics
            .iter()
            .any(|m| m.name == "loss" && m.epoch == Some(3) && m.step == Some(100))
    );
    assert!(
        metrics_data
            .metrics
            .iter()
            .any(|m| m.name == "val_loss" && m.epoch == Some(4) && m.step == Some(250))
    );

    run_async(async {
        let audit_tmp = ws.path().join("audit_tmp");
        std::fs::create_dir_all(&audit_tmp)?;

        let mut notebooks_12 = Vec::new();
        for idx in (0..12u32).rev() {
            notebooks_12.push(format!(
                r#"{{"file":"nb_{idx:02}.ipynb","has_hazards":true}}"#
            ));
        }
        notebooks_12.push(r#"{"file":"nb_00.ipynb","has_hazards":true}"#.to_owned());
        notebooks_12.push(r#"{"file":"clean.ipynb","has_hazards":false}"#.to_owned());

        let crowded_json = format!(
            r#"{{
                "ok": true,
                "result": {{
                    "portability_hazards": [
                        {{"kind": "hardcoded_path", "file": "train.py", "line": 2, "raw": "/home/alice/data"}}
                    ],
                    "undeclared_imports": ["einops"],
                    "notebook_audit": [{}],
                    "risk_flags": [
                        "hardcoded_paths",
                        "missing_dependency_manifest",
                        "no_lockfile",
                        "notebook_state_hazard",
                        "undeclared_imports"
                    ]
                }}
            }}"#,
            notebooks_12.join(",")
        );
        let fixture = ws.path().join("c24_notebooks_12.json");
        std::fs::write(&fixture, crowded_json)?;
        let script = create_fake_manusift_script(ws.path(), "fake_manusift_c24", &fixture)?;

        let adapter = ManuSiftAdapter::new(
            ManuSiftAdapterConfig::new(&script, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let summary = adapter
            .audit(&AuditRequest {
                workspace_root: ws.path().to_path_buf(),
                target_paths: vec![ws.path().to_path_buf()],
                mode: AuditMode::DeterministicStatic,
                timeout_ms: 5_000,
            })
            .await?;

        assert_eq!(summary.verdict, AuditVerdict::Warn);
        let nb_count = summary
            .findings
            .iter()
            .filter(|f| f.rule_id == "notebook.state_hazard")
            .count();
        assert!(
            (1..=4).contains(&nb_count),
            "expected rolled-up notebook finding count in 1..=4, got {nb_count}: {:?}",
            summary.findings
        );
        assert!(
            summary
                .findings
                .iter()
                .any(|f| f.rule_id.starts_with("portability.")),
            "portability finding evicted by notebook storm: {:?}",
            summary.findings
        );
        assert!(
            summary
                .findings
                .iter()
                .any(|f| f.rule_id == "dependency.undeclared_import"),
            "dependency.undeclared_import evicted by notebook storm: {:?}",
            summary.findings
        );
        assert!(
            summary
                .findings
                .iter()
                .any(|f| f.rule_id == "risk_flag.missing_dependency_manifest"),
            "risk_flag.missing_dependency_manifest evicted by notebook storm: {:?}",
            summary.findings
        );
        assert!(
            summary
                .findings
                .iter()
                .any(|f| f.rule_id == "risk_flag.no_lockfile"),
            "risk_flag.no_lockfile evicted by notebook storm: {:?}",
            summary.findings
        );

        let serialized_len = serde_json::to_string(&summary)?.len();
        assert!(
            serialized_len <= 950,
            "12-notebook AuditSummary exceeded 950 B budget: {serialized_len} B"
        );
        assert_eq!(std::fs::read_dir(&audit_tmp)?.count(), 0);
        Ok::<(), Box<dyn Error>>(())
    })??;

    let empty_env = BTreeMap::new();
    let ok_cmd = build_remote_exec_command(
        "/workspace/repo",
        "exp_sub",
        &empty_env,
        &["./run.sh".to_owned()],
    )?;
    assert!(
        ok_cmd.contains("cd -- '/workspace/repo/exp_sub'") && ok_cmd.contains("exec -- './run.sh'"),
        "unexpected remote exec command for ./run.sh: {ok_cmd}"
    );

    let sibling_ok = build_remote_exec_command(
        "/workspace/repo",
        "exp_sub",
        &empty_env,
        &["../sibling/run.sh".to_owned()],
    )?;
    assert!(
        sibling_ok.contains("exec -- '../sibling/run.sh'"),
        "unexpected remote exec command for ../sibling/run.sh: {sibling_ok}"
    );

    let escape_err = build_remote_exec_command(
        "/workspace/repo",
        "exp_sub",
        &empty_env,
        &["../../outside/evil.sh".to_owned()],
    );
    assert!(
        matches!(escape_err, Err(CoreError::PathTraversalDenied(_))),
        "expected PathTraversalDenied for ../../outside/evil.sh from exp_sub, got: {escape_err:?}"
    );

    let root_escape_err = build_remote_exec_command(
        "/workspace/repo",
        ".",
        &empty_env,
        &["../outside/evil.sh".to_owned()],
    );
    assert!(
        matches!(root_escape_err, Err(CoreError::PathTraversalDenied(_))),
        "expected PathTraversalDenied for ../outside/evil.sh from '.', got: {root_escape_err:?}"
    );

    Ok(())
}

#[test]
fn l2_cycle25_multiword_markdown_and_deepspeed_vllm_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c25_multiword_ds_vllm")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let metrics_raw = concat!(
        "Top-1 Acc: 78.4%\n",
        "Top-5 Acc: 94.2%\n",
        "Exact Match: 82.3\n",
        "F1 Score: 86.7\n",
        "CLIP Score: 31.42\n",
        "Mean IoU: 64.8%\n",
        "Total steps: 500\n",
        "Batch size: 32\n",
        "Num steps: 1000\n",
        "| Task | Acc | F1 |\n",
        "| --- | --- | --- |\n",
        "| gsm8k | 78.5 | 81.2 |\n",
        "| mmlu | 69.4 | 71.0 |\n",
    );
    let metrics_chunk = processor.process_chunk(LogStream::Stdout, metrics_raw.as_bytes());
    assert!(!metrics_chunk.has_fatal_trace);
    assert_eq!(
        metrics_chunk.extracted_metrics.len(),
        10,
        "expected exact 10 Cycle 25 metrics, got: {:?}",
        metrics_chunk.extracted_metrics
    );

    let expected_metrics: [(&str, f64, Option<&str>); 10] = [
        ("top_1_acc", 78.4, Some("%")),
        ("top_5_acc", 94.2, Some("%")),
        ("exact_match", 82.3, None),
        ("f1_score", 86.7, None),
        ("clip_score", 31.42, None),
        ("mean_iou", 64.8, Some("%")),
        ("gsm8k/acc", 78.5, None),
        ("gsm8k/f1", 81.2, None),
        ("mmlu/acc", 69.4, None),
        ("mmlu/f1", 71.0, None),
    ];
    for (name, val, unit) in expected_metrics {
        let metric = metrics_chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing expected Cycle 25 metric {name}"))?;
        assert_eq!(
            metric.unit.as_deref(),
            unit,
            "unexpected unit for Cycle 25 metric {name}"
        );
        assert!(
            approx_eq(metric.value_f64.ok_or("finite value")?, val, 1e-6),
            "unexpected value for Cycle 25 metric {name}: {:?}",
            metric.value_f64
        );
    }
    for forbidden in [
        "steps",
        "size",
        "total_steps",
        "batch_size",
        "num_steps",
        "acc",
        "f1",
        "match",
        "score",
        "iou",
        "task",
        "gsm8k",
        "mmlu",
    ] {
        assert!(
            !metrics_chunk
                .extracted_metrics
                .iter()
                .any(|m| m.name == forbidden),
            "unexpected Cycle 25 false positive metric '{forbidden}': {:?}",
            metrics_chunk.extracted_metrics
        );
    }

    let metrics_exp = register_experiment(
        &store,
        "exp_c25_metrics",
        "c25_multiword_markdown_metrics",
        60_000,
    )?;
    store.record_metrics(&metrics_exp, 1, 60_001, &metrics_chunk.extracted_metrics)?;
    let metrics_env = worker.query_log_and_metrics(
        RequestId::new("req_c25_metrics")?,
        LogAndMetricsInput {
            exp_id: metrics_exp,
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(metrics_env.status, EnvelopeStatus::Ok);
    let metrics_data = metrics_env.data.ok_or("missing Cycle 25 metrics data")?;
    assert_eq!(metrics_data.metrics.len(), 10);
    for (name, val, unit) in expected_metrics {
        assert!(
            metrics_data.metrics.iter().any(|m| {
                m.name == name
                    && m.unit.as_deref() == unit
                    && m.value_f64.is_some_and(|v| approx_eq(v, val, 1e-6))
            }),
            "Cycle 25 metric '{name}' missing from WorkerRuntime query: {:?}",
            metrics_data.metrics
        );
    }

    let ds_keys = [
        "activation_checkpointing_config",
        "aio_config",
        "amp_enabled",
        "autotuning_config",
        "bfloat16_config",
        "comms_logger_config",
        "compression_config",
        "curriculum_enabled",
        "data_efficiency_config",
        "eigenvalue_enabled",
        "fp16_config",
        "gradient_accumulation_steps",
        "gradient_clipping",
        "monitor_config",
        "optimizer_params",
        "scheduler_params",
        "sparse_attention",
        "steps_per_print",
        "tensorboard_config",
        "zero_optimization",
    ];
    let vllm_lines = [
        "INFO 12-31 07:10:01 llm_engine.py:237] Initializing an LLM engine (v0.6.3) with config: model=meta-llama/Llama-3.1-8B",
        "INFO 12-31 07:10:02 selector.py:135] Using Flash Attention backend.",
        "INFO 12-31 07:10:03 pynccl.py:63] vLLM is using nccl==2.20.5",
        "INFO 12-31 07:10:04 weight_utils.py:243] Using model weights format [*.safetensors]",
        "(EngineCore_0 pid=18492) INFO 12-31 07:10:05 model_runner.py:1072] Loading model weights took 14.9595 GB",
        "(RayWorkerWrapper pid=18493) INFO 12-31 07:10:06 worker.py:241] Memory profiling takes 1.23 seconds",
        "INFO 12-31 07:10:07 [cache_engine.py:52] # GPU blocks: 4096, # CPU blocks: 512",
        "INFO 12-31 07:10:08 model_runner.py:1415] Capturing cudagraphs for decoding.",
        "INFO 12-31 07:10:09 model_runner.py:1530] Graph capturing finished in 8 secs, took 0.42 GiB",
        "INFO 12-31 07:10:10 engine_client.py:112] init engine (profile, create kv cache, warmup model) took 21.45 seconds",
    ];

    let mut raw = String::new();
    for (idx, key) in ds_keys.iter().enumerate() {
        let _ = writeln!(
            raw,
            "[2026-12-31 07:10:{idx:02},123] [INFO] [config.py:1004:print]   {key} ..................... {{enabled: False}}"
        );
    }
    for line in vllm_lines {
        let _ = writeln!(raw, "{line}");
    }
    raw.push_str(
        "WARNING 12-31 07:10:11 worker.py:402] KV cache utilization reached 98.5% before allocation\n",
    );
    raw.push_str("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n");

    let processed = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        processed.raw_bytes as u64,
        processed.compacted_bytes as u64,
        processed.has_fatal_trace,
    );

    assert!(processed.has_fatal_trace);
    assert!(
        processed.compacted_bytes * 5 <= processed.raw_bytes && stats.compression_ratio >= 0.80,
        "expected >= 80% compaction for DeepSpeed+vLLM log, got ratio={:.4} ({} -> {})",
        stats.compression_ratio,
        processed.raw_bytes,
        processed.compacted_bytes
    );
    assert!(processed.compacted_text.contains(
        "WARNING 12-31 07:10:11 worker.py:402] KV cache utilization reached 98.5% before allocation"
    ));
    assert!(
        processed
            .compacted_text
            .contains("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB")
    );

    let compact_exp = register_experiment(
        &store,
        "exp_c25_ds_vllm",
        "c25_deepspeed_vllm_compact",
        60_100,
    )?;
    persist_processed_chunk(&store, &compact_exp, 1, 60_101, &processed)?;
    let bounded = worker.query_log_and_metrics_json(
        RequestId::new("req_c25_ds_vllm_summary")?,
        LogAndMetricsInput {
            exp_id: compact_exp,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 25 summary response exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded.len()
    );
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    let data = parsed.data.ok_or("missing Cycle 25 summary data")?;
    assert!(data.compression.has_fatal_trace);
    assert!(
        data.log_lines
            .iter()
            .any(|line| line.text.contains("RuntimeError: CUDA out of memory")),
        "RuntimeError: CUDA out of memory missing from Cycle 25 summary: {:?}",
        data.log_lines
    );

    Ok(())
}

#[test]
fn l2_cycle26_quoted_phrase_store_parity_metrics_and_ray_lightning_lock()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c26_phrase_metrics_ray")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let phrase_exp = register_experiment(
        &store,
        "exp_c26_quoted_phrase_parity",
        "c26_quoted_phrase_parity",
        70_000,
    )?;
    for idx in 0..6u64 {
        let decoy = format!("INFO chunk_{idx} out-of-memory guard enabled on device {idx}");
        persist_raw_chunk(
            &store,
            &phrase_exp,
            LogStream::Stdout,
            idx + 1,
            70_001 + i64::try_from(idx)?,
            &decoy,
            false,
        )?;
    }
    persist_raw_chunk(
        &store,
        &phrase_exp,
        LogStream::Stderr,
        7,
        70_010,
        "FATAL real out of memory event REAL_PHRASE_SENTINEL",
        true,
    )?;

    let empty_hits = store.search_logs_fts(&phrase_exp, "\"out of memory\"", None, None, 0)?;
    assert!(empty_hits.is_empty());

    let store_hits = store.search_logs_fts(&phrase_exp, "\"out of memory\"", None, None, 3)?;
    assert_eq!(
        store_hits.len(),
        1,
        "expected exactly 1 SQLite quoted-phrase hit, got: {store_hits:?}"
    );
    assert_eq!(store_hits[0].seq, 7);
    assert_eq!(store_hits[0].stream, LogStream::Stderr);
    assert!(store_hits[0].content_text.contains("REAL_PHRASE_SENTINEL"));
    assert!(
        store_hits
            .iter()
            .all(|chunk| !chunk.content_text.contains("out-of-memory")),
        "SQLite quoted-phrase search leaked hyphenated decoy: {store_hits:?}"
    );

    let bounded_search = worker.query_log_and_metrics_json(
        RequestId::new("req_c26_quoted_phrase_parity")?,
        LogAndMetricsInput {
            exp_id: phrase_exp,
            mode: LogQueryMode::Search,
            query: Some("\"out of memory\"".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(3),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_search.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 26 quoted-phrase search exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_search.len()
    );
    let parsed_search: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_search.as_str())?;
    assert_eq!(parsed_search.status, EnvelopeStatus::Ok);
    let search_data = parsed_search
        .data
        .ok_or("missing Cycle 26 quoted-phrase search data")?;
    assert_eq!(
        search_data.log_lines.len(),
        store_hits.len(),
        "WorkerRuntime vs SQLite quoted-phrase hit count mismatch: worker={:?} sqlite={:?}",
        search_data.log_lines,
        store_hits
    );
    assert_eq!(search_data.log_lines[0].seq, store_hits[0].seq);
    assert_eq!(search_data.log_lines[0].stream, store_hits[0].stream);
    assert!(
        search_data.log_lines[0]
            .text
            .contains("REAL_PHRASE_SENTINEL")
    );
    assert!(
        search_data
            .log_lines
            .iter()
            .all(|line| !line.text.contains("out-of-memory")),
        "WorkerRuntime quoted-phrase search leaked hyphenated decoy: {:?}",
        search_data.log_lines
    );

    let metrics_raw = concat!(
        "Best Val Acc = 91.42%\n",
        "Mean Reward = 412.5\n",
        "Train Accuracy: 980/1000 (98.00%)\n",
        "Test Accuracy: 924/1000 (92.40%)\n",
        "Batch size = 32\n",
        "Total steps = 500\n",
    );
    let metrics_chunk = processor.process_chunk(LogStream::Stdout, metrics_raw.as_bytes());
    assert!(!metrics_chunk.has_fatal_trace);
    assert_eq!(
        metrics_chunk.extracted_metrics.len(),
        4,
        "expected exact 4 Cycle 26 metrics, got: {:?}",
        metrics_chunk.extracted_metrics
    );

    let expected_metrics: [(&str, f64, Option<&str>); 4] = [
        ("best_val_acc", 91.42, Some("%")),
        ("mean_reward", 412.5, None),
        ("train_accuracy", 98.0, Some("%")),
        ("test_accuracy", 92.4, Some("%")),
    ];
    for (name, val, unit) in expected_metrics {
        let metric = metrics_chunk
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing expected Cycle 26 metric {name}"))?;
        assert_eq!(
            metric.unit.as_deref(),
            unit,
            "unexpected unit for Cycle 26 metric {name}"
        );
        assert!(
            approx_eq(metric.value_f64.ok_or("finite value")?, val, 1e-6),
            "unexpected value for Cycle 26 metric {name}: {:?}",
            metric.value_f64
        );
    }
    for forbidden in [
        "size",
        "steps",
        "batch_size",
        "total_steps",
        "acc",
        "accuracy",
        "reward",
    ] {
        assert!(
            !metrics_chunk
                .extracted_metrics
                .iter()
                .any(|m| m.name == forbidden),
            "unexpected Cycle 26 false positive metric '{forbidden}': {:?}",
            metrics_chunk.extracted_metrics
        );
    }

    let metrics_exp = register_experiment(
        &store,
        "exp_c26_metrics",
        "c26_multiword_eq_fraction_metrics",
        70_100,
    )?;
    store.record_metrics(&metrics_exp, 1, 70_101, &metrics_chunk.extracted_metrics)?;
    let metrics_env = worker.query_log_and_metrics(
        RequestId::new("req_c26_metrics")?,
        LogAndMetricsInput {
            exp_id: metrics_exp,
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(metrics_env.status, EnvelopeStatus::Ok);
    let metrics_data = metrics_env.data.ok_or("missing Cycle 26 metrics data")?;
    assert_eq!(metrics_data.metrics.len(), 4);
    for (name, val, unit) in expected_metrics {
        assert!(
            metrics_data.metrics.iter().any(|m| {
                m.name == name
                    && m.unit.as_deref() == unit
                    && m.value_f64.is_some_and(|v| approx_eq(v, val, 1e-6))
            }),
            "Cycle 26 metric '{name}' missing from WorkerRuntime query: {:?}",
            metrics_data.metrics
        );
    }

    let mut ray_raw = String::new();
    ray_raw.push_str(
        "2026-12-31 07:40:01,123\tINFO worker.py:1749 -- Started a local Ray instance. View the dashboard at 127.0.0.1:8265\n",
    );
    for idx in 0..10u32 {
        let pid = 12301 + idx;
        let _ = writeln!(
            ray_raw,
            "(RayWorkerWrapper pid={pid}) INFO 12-31 07:40:02 worker.py:227] Initializing worker rank {idx}"
        );
    }
    ray_raw.push_str("GPU available: True (cuda), used: True\n");
    ray_raw.push_str("TPU available: False, using: 0 TPU cores\n");
    ray_raw.push_str("HPU available: False, using: 0 HPUs\n");
    ray_raw.push_str("MPS available: False, using: 0 MPS devices\n");
    for rank in 0..8u32 {
        let member = rank + 1;
        let _ = writeln!(
            ray_raw,
            "Initializing distributed: GLOBAL_RANK: {rank}, MEMBER: {member}/8"
        );
    }
    for rank in 0..8u32 {
        let _ = writeln!(
            ray_raw,
            "LOCAL_RANK: {rank} - CUDA_VISIBLE_DEVICES: [0,1,2,3,4,5,6,7]"
        );
    }
    ray_raw.push_str(
        "(RayWorkerWrapper pid=12303) WARNING 12-31 07:40:05 worker.py:310] Slow interconnect on rank 2\n",
    );
    ray_raw.push_str("RuntimeError: NCCL communicator was aborted on rank 3\n");

    let ray_processed = processor.process_chunk(LogStream::Stderr, ray_raw.as_bytes());
    let ray_stats = CompressionStats::from_totals(
        ray_processed.raw_bytes as u64,
        ray_processed.compacted_bytes as u64,
        ray_processed.has_fatal_trace,
    );

    assert!(ray_processed.has_fatal_trace);
    assert!(
        ray_processed.compacted_bytes * 5 <= ray_processed.raw_bytes
            && ray_stats.compression_ratio >= 0.80,
        "expected >= 80% compaction for Ray+Lightning log, got ratio={:.4} ({} -> {})",
        ray_stats.compression_ratio,
        ray_processed.raw_bytes,
        ray_processed.compacted_bytes
    );
    assert!(ray_processed.compacted_text.contains(
        "(RayWorkerWrapper pid=12303) WARNING 12-31 07:40:05 worker.py:310] Slow interconnect on rank 2"
    ));
    assert!(
        ray_processed
            .compacted_text
            .contains("RuntimeError: NCCL communicator was aborted on rank 3")
    );

    let ray_exp = register_experiment(
        &store,
        "exp_c26_ray_lightning",
        "c26_ray_lightning_compact",
        70_200,
    )?;
    persist_processed_chunk(&store, &ray_exp, 1, 70_201, &ray_processed)?;
    let bounded_ray = worker.query_log_and_metrics_json(
        RequestId::new("req_c26_ray_lightning_summary")?,
        LogAndMetricsInput {
            exp_id: ray_exp,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_ray.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 26 Ray+Lightning summary exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_ray.len()
    );
    let parsed_ray: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_ray.as_str())?;
    assert_eq!(parsed_ray.status, EnvelopeStatus::Ok);
    let ray_data = parsed_ray
        .data
        .ok_or("missing Cycle 26 Ray+Lightning summary data")?;
    assert!(ray_data.compression.has_fatal_trace);
    assert!(
        ray_data.log_lines.iter().any(|line| line
            .text
            .contains("RuntimeError: NCCL communicator was aborted on rank 3")),
        "RuntimeError missing from Cycle 26 Ray+Lightning summary: {:?}",
        ray_data.log_lines
    );

    Ok(())
}

fn write_noninteractive_env_probe_script(dir: &Path, name: &str) -> Result<String, Box<dyn Error>> {
    #[cfg(windows)]
    {
        let filename = format!("{name}.cmd");
        let path = dir.join(&filename);
        let content = concat!(
            "@echo off\r\n",
            "echo DEBIAN_FRONTEND=%DEBIAN_FRONTEND%\r\n",
            "echo GIT_TERMINAL_PROMPT=%GIT_TERMINAL_PROMPT%\r\n",
            "echo PIP_NO_INPUT=%PIP_NO_INPUT%\r\n",
            "echo PYTHONUNBUFFERED=%PYTHONUNBUFFERED%\r\n",
            "echo PYTHONIOENCODING=%PYTHONIOENCODING%\r\n",
        );
        write_executable_script(&path, content)?;
        Ok(format!("./{filename}"))
    }

    #[cfg(not(windows))]
    {
        let filename = format!("{name}.sh");
        let path = dir.join(&filename);
        let content = concat!(
            "#!/bin/sh\n",
            "printf 'DEBIAN_FRONTEND=%s\\n' \"$DEBIAN_FRONTEND\"\n",
            "printf 'GIT_TERMINAL_PROMPT=%s\\n' \"$GIT_TERMINAL_PROMPT\"\n",
            "printf 'PIP_NO_INPUT=%s\\n' \"$PIP_NO_INPUT\"\n",
            "printf 'PYTHONUNBUFFERED=%s\\n' \"$PYTHONUNBUFFERED\"\n",
            "printf 'PYTHONIOENCODING=%s\\n' \"$PYTHONIOENCODING\"\n",
        );
        write_executable_script(&path, content)?;
        Ok(format!("./{filename}"))
    }
}

#[test]
fn c27_keras3_bar_and_rich_table_border_compaction_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c27_keras3_bar")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let mut bar_raw = String::new();
    bar_raw.push_str("Epoch 1/5\n");
    for step in 1..=24usize {
        let cur = step * 40;
        let filled = "\u{2501}".repeat(step);
        let unfilled = "\u{2500}".repeat(25 - step);
        let sec = step / 2;
        let acc = 0.78 + (step as f64) * 0.0052;
        let loss = 0.48 - (step as f64) * 0.0095;
        let _ = writeln!(
            bar_raw,
            "{cur}/1000 {filled}{unfilled} {sec}s 10ms/step - accuracy: {acc:.4} - loss: {loss:.4}"
        );
    }
    let final_epoch_line = "1000/1000 \u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501} 12s 10ms/step - accuracy: 0.9124 - loss: 0.2415 - val_accuracy: 0.8932 - val_loss: 0.3102";
    bar_raw.push_str(final_epoch_line);
    bar_raw.push('\n');
    for step in 1..=20usize {
        let pct = step * 5;
        let tip = if step % 2 == 0 {
            "\u{257A}"
        } else {
            "\u{2578}"
        };
        let filled = "\u{2501}".repeat(step);
        let unfilled = "\u{2500}".repeat(20 - step);
        let _ = writeln!(
            bar_raw,
            "Evaluating {filled}{tip}{unfilled} {pct:3}% 0:00:{step:02}"
        );
    }

    let bar_processed = processor.process_chunk(LogStream::Stdout, bar_raw.as_bytes());
    let bar_stats = CompressionStats::from_totals(
        bar_processed.raw_bytes as u64,
        bar_processed.compacted_bytes as u64,
        bar_processed.has_fatal_trace,
    );

    assert!(!bar_processed.has_fatal_trace);
    assert!(
        bar_processed.compacted_bytes * 5 <= bar_processed.raw_bytes
            && bar_stats.compression_ratio >= 0.80,
        "expected >= 0.80 compaction ratio on Cycle 27 Keras 3 / Rich bars, got {:.4} ({} -> {} B)\n{}",
        bar_stats.compression_ratio,
        bar_processed.raw_bytes,
        bar_processed.compacted_bytes,
        bar_processed.compacted_text
    );
    assert!(bar_processed.compacted_text.contains("[repeated "));
    assert!(bar_processed.compacted_text.contains(final_epoch_line));

    let proc_val_acc = bar_processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_accuracy")
        .ok_or("missing val_accuracy from Keras 3 final epoch")?;
    assert!(approx_eq(
        proc_val_acc.value_f64.ok_or("missing val_accuracy value")?,
        0.8932,
        1e-6
    ));
    let proc_val_loss = bar_processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "val_loss")
        .ok_or("missing val_loss from Keras 3 final epoch")?;
    assert!(approx_eq(
        proc_val_loss.value_f64.ok_or("missing val_loss value")?,
        0.3102,
        1e-6
    ));
    let proc_last_acc = bar_processed
        .extracted_metrics
        .iter()
        .rev()
        .find(|m| m.name == "accuracy")
        .ok_or("missing accuracy from Keras 3 stream")?;
    assert!(approx_eq(
        proc_last_acc.value_f64.ok_or("missing accuracy value")?,
        0.9124,
        1e-6
    ));
    let proc_last_loss = bar_processed
        .extracted_metrics
        .iter()
        .rev()
        .find(|m| m.name == "loss")
        .ok_or("missing loss from Keras 3 stream")?;
    assert!(approx_eq(
        proc_last_loss.value_f64.ok_or("missing loss value")?,
        0.2415,
        1e-6
    ));

    let table_lines = [
        "\u{250C}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{252C}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2510}",
        "\u{2502} Metric       \u{2502} Value    \u{2502}",
        "\u{251C}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{253C}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2524}",
        "\u{2502} train_acc    \u{2502} 0.9124   \u{2502}",
        "\u{2502} val_accuracy \u{2502} 0.8932   \u{2502}",
        "\u{2502} val_loss     \u{2502} 0.3102   \u{2502}",
        "\u{2514}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2534}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2518}",
        "+--------------+----------+",
        "| Summary      | Status   |",
        "+--------------+----------+",
        "| checkpoint   | saved    |",
        "+--------------+----------+",
    ];
    let mut table_raw = String::new();
    for line in table_lines {
        let _ = writeln!(table_raw, "{line}");
    }
    let table_processed = processor.process_chunk(LogStream::Stdout, table_raw.as_bytes());
    assert!(!table_processed.has_fatal_trace);
    assert!(
        !table_processed.compacted_text.contains("[repeated "),
        "Rich/ASCII table lines were unexpectedly collapsed: {}",
        table_processed.compacted_text
    );
    assert_eq!(table_processed.compacted_line_count, table_lines.len());
    for line in table_lines {
        assert!(
            table_processed
                .compacted_text
                .lines()
                .any(|out| out == line),
            "Rich/ASCII table line mangled or lost: expected {line:?} in {:?}",
            table_processed.compacted_text
        );
    }

    let exp_id = register_experiment(&store, "exp_c27_keras3_bar", "c27_keras3_bar", 80_000)?;
    persist_processed_chunk(&store, &exp_id, 1, 80_001, &bar_processed)?;
    persist_processed_chunk(&store, &exp_id, 2, 80_002, &table_processed)?;
    store.record_metrics(&exp_id, 1, 80_001, &bar_processed.extracted_metrics)?;

    let store_metrics = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(vec!["val_accuracy".to_owned(), "val_loss".to_owned()]),
        limit: 10,
    })?;
    assert_eq!(store_metrics.len(), 2);
    assert!(store_metrics.iter().any(|m| {
        m.name == "val_accuracy" && m.value_f64.is_some_and(|v| approx_eq(v, 0.8932, 1e-6))
    }));
    assert!(store_metrics.iter().any(|m| {
        m.name == "val_loss" && m.value_f64.is_some_and(|v| approx_eq(v, 0.3102, 1e-6))
    }));

    let metrics_env = worker.query_log_and_metrics(
        RequestId::new("req_c27_keras3_bar_metrics")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: Some(vec!["val_accuracy".to_owned(), "val_loss".to_owned()]),
            cursor: None,
            limit: Some(10),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(metrics_env.status, EnvelopeStatus::Ok);
    let metrics_data = metrics_env
        .data
        .ok_or("missing Cycle 27 Keras 3 metrics data")?;
    assert_eq!(metrics_data.metrics.len(), 2);
    assert!(metrics_data.metrics.iter().any(|m| {
        m.name == "val_accuracy" && m.value_f64.is_some_and(|v| approx_eq(v, 0.8932, 1e-6))
    }));
    assert!(metrics_data.metrics.iter().any(|m| {
        m.name == "val_loss" && m.value_f64.is_some_and(|v| approx_eq(v, 0.3102, 1e-6))
    }));

    let bounded_tail = worker.query_log_and_metrics_json(
        RequestId::new("req_c27_keras3_bar_tail")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Tail,
            query: None,
            stream: Some(LogStream::Stdout),
            metric_names: None,
            cursor: None,
            limit: Some(50),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_tail.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 27 Keras 3 tail exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_tail.len()
    );
    let parsed_tail: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_tail.as_str())?;
    assert_eq!(parsed_tail.status, EnvelopeStatus::Ok);
    let tail_data = parsed_tail
        .data
        .ok_or("missing Cycle 27 Keras 3 tail data")?;
    assert!(
        tail_data
            .log_lines
            .iter()
            .any(|line| line.text == final_epoch_line),
        "final Keras 3 epoch line missing from WorkerRuntime tail: {:?}",
        tail_data.log_lines
    );
    for table_line in table_lines {
        assert!(
            tail_data
                .log_lines
                .iter()
                .any(|line| line.text == table_line),
            "Rich/ASCII table border line {table_line:?} missing from WorkerRuntime tail: {:?}",
            tail_data.log_lines
        );
    }

    Ok(())
}

#[test]
fn c27_nn_module_dump_compaction_and_summary_parity_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c27_nn_module_dump")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let mut dump_raw = String::new();
    dump_raw.push_str("LlamaForCausalLM(\n");
    dump_raw.push_str("  (model): LlamaModel(\n");
    dump_raw.push_str("    (embed_tokens): Embedding(128256, 4096)\n");
    dump_raw.push_str("    (layers): ModuleList(\n");
    for layer in 0..12usize {
        let _ = writeln!(dump_raw, "      ({layer}): LlamaDecoderLayer(");
        dump_raw.push_str("        (self_attn): LlamaSdpaAttention(\n");
        dump_raw.push_str(
            "          (q_proj): Linear(in_features=4096, out_features=4096, bias=False)\n",
        );
        dump_raw.push_str(
            "          (k_proj): Linear(in_features=4096, out_features=1024, bias=False)\n",
        );
        dump_raw.push_str(
            "          (v_proj): Linear(in_features=4096, out_features=1024, bias=False)\n",
        );
        dump_raw.push_str(
            "          (o_proj): Linear(in_features=4096, out_features=4096, bias=False)\n",
        );
        dump_raw.push_str("          (rotary_emb): LlamaRotaryEmbedding()\n");
        dump_raw.push_str("        )\n");
        dump_raw.push_str("        (mlp): LlamaMLP(\n");
        dump_raw.push_str(
            "          (gate_proj): Linear(in_features=4096, out_features=14336, bias=False)\n",
        );
        dump_raw.push_str(
            "          (up_proj): Linear(in_features=4096, out_features=14336, bias=False)\n",
        );
        dump_raw.push_str(
            "          (down_proj): Linear(in_features=4096, out_features=4096, bias=False)\n",
        );
        dump_raw.push_str("          (act_fn): SiLU()\n");
        dump_raw.push_str("        )\n");
        dump_raw.push_str("        (input_layernorm): LlamaRMSNorm((4096,), eps=1e-05)\n");
        dump_raw.push_str("        (post_attention_layernorm): LlamaRMSNorm((4096,), eps=1e-05)\n");
        dump_raw.push_str("      )\n");
    }
    dump_raw.push_str("    )\n");
    dump_raw.push_str("    (norm): LlamaRMSNorm((4096,), eps=1e-05)\n");
    dump_raw.push_str("  )\n");
    dump_raw.push_str("  (lm_head): Linear(in_features=4096, out_features=128256, bias=False)\n");
    dump_raw.push_str(")\n");
    let fatal_line = "RuntimeError: CUDA out of memory. Tried to allocate 4.00 GiB (c27_nn_module_dump_sentinel)";
    dump_raw.push_str(fatal_line);
    dump_raw.push('\n');

    let dump_only_processed = processor.process_chunk(LogStream::Stderr, dump_raw.as_bytes());
    let dump_only_stats = CompressionStats::from_totals(
        dump_only_processed.raw_bytes as u64,
        dump_only_processed.compacted_bytes as u64,
        dump_only_processed.has_fatal_trace,
    );
    assert!(dump_only_processed.has_fatal_trace);
    assert!(
        dump_only_stats.compression_ratio >= 0.82,
        "expected >= 0.82 compaction ratio on LlamaForCausalLM dump, got {:.4} ({} -> {} B)\n{}",
        dump_only_stats.compression_ratio,
        dump_only_processed.raw_bytes,
        dump_only_processed.compacted_bytes,
        dump_only_processed.compacted_text
    );
    assert!(
        dump_only_processed
            .compacted_text
            .contains("LlamaForCausalLM(")
    );
    assert!(dump_only_processed.compacted_text.contains("[repeated "));
    assert!(dump_only_processed.compacted_text.contains(fatal_line));

    let mut padded_raw = dump_raw;
    for token in TEARDOWN_TOKENS.iter().take(25) {
        let _ = writeln!(padded_raw, "teardown_stage {token} flush_ok");
    }

    let padded_processed = processor.process_chunk(LogStream::Stderr, padded_raw.as_bytes());
    let padded_stats = CompressionStats::from_totals(
        padded_processed.raw_bytes as u64,
        padded_processed.compacted_bytes as u64,
        padded_processed.has_fatal_trace,
    );
    assert!(padded_processed.has_fatal_trace);
    assert!(
        padded_stats.compression_ratio >= 0.82,
        "expected >= 0.82 compaction ratio on padded LlamaForCausalLM dump, got {:.4} ({} -> {} B)",
        padded_stats.compression_ratio,
        padded_processed.raw_bytes,
        padded_processed.compacted_bytes
    );
    assert!(
        padded_processed.compacted_line_count >= 28,
        "expected distinct teardown lines not to fold, got compacted_line_count={}",
        padded_processed.compacted_line_count
    );

    let exp_id = register_experiment(
        &store,
        "exp_c27_nn_module_dump",
        "c27_nn_module_dump",
        80_100,
    )?;
    persist_processed_chunk(&store, &exp_id, 1, 80_101, &padded_processed)?;

    let bounded_tail = worker.query_log_and_metrics_json(
        RequestId::new("req_c27_nn_module_dump_tail")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Tail,
            query: None,
            stream: Some(LogStream::Stderr),
            metric_names: None,
            cursor: None,
            limit: Some(50),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_tail.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 27 nn.Module tail exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_tail.len()
    );
    let parsed_tail: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_tail.as_str())?;
    assert_eq!(parsed_tail.status, EnvelopeStatus::Ok);
    let tail_data = parsed_tail
        .data
        .ok_or("missing Cycle 27 nn.Module tail data")?;
    assert!(
        tail_data
            .log_lines
            .iter()
            .any(|line| line.text == "LlamaForCausalLM("),
        "LlamaForCausalLM( header missing from WorkerRuntime tail: {:?}",
        tail_data.log_lines
    );
    assert!(
        tail_data
            .log_lines
            .iter()
            .any(|line| line.text == fatal_line),
        "RuntimeError missing from WorkerRuntime tail: {:?}",
        tail_data.log_lines
    );

    let bounded_summary = worker.query_log_and_metrics_json(
        RequestId::new("req_c27_nn_module_dump_summary")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_summary.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 27 nn.Module summary exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_summary.len()
    );
    let parsed_summary: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_summary.as_str())?;
    assert_eq!(parsed_summary.status, EnvelopeStatus::Ok);
    let summary_data = parsed_summary
        .data
        .ok_or("missing Cycle 27 nn.Module summary data")?;
    assert!(summary_data.compression.has_fatal_trace);
    assert!(
        summary_data
            .log_lines
            .iter()
            .any(|line| line.text == fatal_line),
        "RuntimeError missing from WorkerRuntime summary.log_lines: {:?}",
        summary_data.log_lines
    );

    Ok(())
}

#[test]
fn c27_debian_frontend_default_and_override_e2e_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c27_debian_frontend")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store)?;
    let probe_cmd = write_noninteractive_env_probe_script(ws.path(), "probe_c27_debian_frontend")?;

    run_async(async {
        let default_submit = worker
            .submit_experiment(
                RequestId::new("req_c27_debian_default_submit")?,
                ExpSubmitInput {
                    name: "c27_debian_frontend_default".to_owned(),
                    command: vec![probe_cmd.clone()],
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
        assert_eq!(default_submit.status, EnvelopeStatus::Ok);
        let default_exp_id = default_submit
            .data
            .ok_or("missing default submit data")?
            .exp_id;
        let default_record = worker.wait_for_experiment(&default_exp_id).await?;
        assert_eq!(default_record.status, ExperimentStatus::Succeeded);
        assert_eq!(default_record.exit_code, Some(0));

        let default_tail_json = worker.query_log_and_metrics_json(
            RequestId::new("req_c27_debian_default_tail")?,
            LogAndMetricsInput {
                exp_id: default_exp_id,
                mode: LogQueryMode::Tail,
                query: None,
                stream: Some(LogStream::Stdout),
                metric_names: None,
                cursor: None,
                limit: Some(20),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(
            default_tail_json.len() <= MAX_ENVELOPE_BYTES,
            "default env tail exceeded {MAX_ENVELOPE_BYTES} B: {} B",
            default_tail_json.len()
        );
        let default_tail: ResponseEnvelope<LogAndMetricsData> =
            serde_json::from_str(default_tail_json.as_str())?;
        assert_eq!(default_tail.status, EnvelopeStatus::Ok);
        let default_lines = default_tail
            .data
            .ok_or("missing default tail data")?
            .log_lines;
        for expected in [
            "DEBIAN_FRONTEND=noninteractive",
            "GIT_TERMINAL_PROMPT=0",
            "PIP_NO_INPUT=1",
            "PYTHONUNBUFFERED=1",
            "PYTHONIOENCODING=utf-8",
        ] {
            assert!(
                default_lines
                    .iter()
                    .any(|line| line.text.trim() == expected),
                "missing default noninteractive env line {expected:?} in {default_lines:?}"
            );
        }

        let mut override_env = BTreeMap::new();
        override_env.insert("DEBIAN_FRONTEND".to_owned(), "readline".to_owned());
        let override_submit = worker
            .submit_experiment(
                RequestId::new("req_c27_debian_override_submit")?,
                ExpSubmitInput {
                    name: "c27_debian_frontend_override".to_owned(),
                    command: vec![probe_cmd],
                    cwd_rel: None,
                    env: override_env,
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
        assert_eq!(override_submit.status, EnvelopeStatus::Ok);
        let override_exp_id = override_submit
            .data
            .ok_or("missing override submit data")?
            .exp_id;
        let override_record = worker.wait_for_experiment(&override_exp_id).await?;
        assert_eq!(override_record.status, ExperimentStatus::Succeeded);
        assert_eq!(override_record.exit_code, Some(0));

        let override_tail_json = worker.query_log_and_metrics_json(
            RequestId::new("req_c27_debian_override_tail")?,
            LogAndMetricsInput {
                exp_id: override_exp_id,
                mode: LogQueryMode::Tail,
                query: None,
                stream: Some(LogStream::Stdout),
                metric_names: None,
                cursor: None,
                limit: Some(20),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(
            override_tail_json.len() <= MAX_ENVELOPE_BYTES,
            "override env tail exceeded {MAX_ENVELOPE_BYTES} B: {} B",
            override_tail_json.len()
        );
        let override_tail: ResponseEnvelope<LogAndMetricsData> =
            serde_json::from_str(override_tail_json.as_str())?;
        assert_eq!(override_tail.status, EnvelopeStatus::Ok);
        let override_lines = override_tail
            .data
            .ok_or("missing override tail data")?
            .log_lines;
        assert!(
            override_lines
                .iter()
                .any(|line| line.text.trim() == "DEBIAN_FRONTEND=readline"),
            "DEBIAN_FRONTEND=readline override did not win in {override_lines:?}"
        );
        assert!(
            !override_lines
                .iter()
                .any(|line| line.text.trim() == "DEBIAN_FRONTEND=noninteractive"),
            "default DEBIAN_FRONTEND=noninteractive leaked despite override in {override_lines:?}"
        );
        for expected in [
            "GIT_TERMINAL_PROMPT=0",
            "PIP_NO_INPUT=1",
            "PYTHONUNBUFFERED=1",
            "PYTHONIOENCODING=utf-8",
        ] {
            assert!(
                override_lines
                    .iter()
                    .any(|line| line.text.trim() == expected),
                "missing sibling default env line {expected:?} in {override_lines:?}"
            );
        }

        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })??;

    Ok(())
}

fn assert_c28_fatal_parity_batch(
    label: &str,
    base_ts: i64,
    positives: &[PositiveFatalCase],
    negatives: &[NegativeBenignCase],
) -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new(label)?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    for (idx, case) in positives.iter().enumerate() {
        let raw = build_padded_fatal_chunk(case.fatal_payload);
        let processed = processor.process_chunk(case.stream, raw.as_bytes());
        assert!(
            processed.has_fatal_trace,
            "DeterministicLogProcessor missed Cycle 28 fatal case '{}'",
            case.case_id
        );
        assert!(
            processed.compacted_line_count >= 45,
            "Cycle 28 fatal case '{}' unexpectedly folded teardown lines: compacted_line_count={}",
            case.case_id,
            processed.compacted_line_count
        );

        let exp_id = register_experiment(
            &store,
            &format!("exp_{label}_pos_{idx:02}"),
            case.case_id,
            base_ts + i64::try_from(idx)?,
        )?;
        persist_processed_chunk(
            &store,
            &exp_id,
            1,
            base_ts + 100 + i64::try_from(idx)?,
            &processed,
        )?;

        let bounded = worker.query_log_and_metrics_json(
            RequestId::new(format!("req_{label}_pos_{idx:02}"))?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(
            bounded.len() <= MAX_ENVELOPE_BYTES,
            "Cycle 28 summary exceeded {MAX_ENVELOPE_BYTES} B for '{}': {} B",
            case.case_id,
            bounded.len()
        );
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(
            parsed.status,
            EnvelopeStatus::Ok,
            "summary query failed for Cycle 28 case '{}'",
            case.case_id
        );
        let summary = parsed
            .data
            .ok_or_else(|| format!("missing summary data for Cycle 28 case '{}'", case.case_id))?;
        assert!(
            summary.compression.has_fatal_trace,
            "summary.compression.has_fatal_trace was false for Cycle 28 case '{}'",
            case.case_id
        );
        for &sentinel in case.expected_sentinels {
            assert!(
                summary
                    .log_lines
                    .iter()
                    .any(|line| line.text.contains(sentinel)),
                "split-brain drift on Cycle 28 case '{}': expected sentinel {:?} in summary.log_lines={:?}",
                case.case_id,
                sentinel,
                summary.log_lines
            );
        }
    }

    for (idx, case) in negatives.iter().enumerate() {
        let raw = build_padded_negative_chunk(case.payload);
        let processed = processor.process_chunk(case.stream, raw.as_bytes());
        assert!(
            !processed.has_fatal_trace,
            "DeterministicLogProcessor false-positived Cycle 28 benign case '{}': {:?}",
            case.case_id, case.payload
        );
        assert!(
            processed.compacted_line_count >= 36,
            "Cycle 28 benign case '{}' unexpectedly folded teardown lines: compacted_line_count={}",
            case.case_id,
            processed.compacted_line_count
        );

        let exp_id = register_experiment(
            &store,
            &format!("exp_{label}_neg_{idx:02}"),
            case.case_id,
            base_ts + 500 + i64::try_from(idx)?,
        )?;
        persist_processed_chunk(
            &store,
            &exp_id,
            1,
            base_ts + 600 + i64::try_from(idx)?,
            &processed,
        )?;

        let bounded = worker.query_log_and_metrics_json(
            RequestId::new(format!("req_{label}_neg_{idx:02}"))?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(
            bounded.len() <= MAX_ENVELOPE_BYTES,
            "Cycle 28 anti-FP summary exceeded {MAX_ENVELOPE_BYTES} B for '{}': {} B",
            case.case_id,
            bounded.len()
        );
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        let summary = parsed.data.ok_or_else(|| {
            format!(
                "missing summary data for Cycle 28 benign case '{}'",
                case.case_id
            )
        })?;
        assert!(
            !summary.compression.has_fatal_trace,
            "summary.compression.has_fatal_trace false-positived Cycle 28 benign case '{}'",
            case.case_id
        );
        assert!(
            summary
                .log_lines
                .iter()
                .all(|line| !line.text.contains(case.payload)),
            "summary.rs promoted Cycle 28 benign case '{}' as fatal ahead of teardown lines: {:?}",
            case.case_id,
            summary.log_lines
        );
    }

    Ok(())
}

#[test]
fn c28_iou_range_metrics_zero_corruption_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c28_iou_range")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let raw = concat!(
        "mAP@0.5:0.95: 0.412\n",
        "AP@0.50:0.95 = 42.3\n",
        "mAP@0.50:0.95: 51.4%\n",
        "AR@0.5:0.95 = 0.628\n",
        "user@host:22\n",
        "root@10.0.0.1:22\n",
        "12:34:56 INFO evaluation finished cleanly\n",
    );

    let processed = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!processed.has_fatal_trace);
    assert_eq!(
        processed.extracted_metrics.len(),
        4,
        "expected exact 4 Cycle 28 IoU-range metrics, got: {:?}",
        processed.extracted_metrics
    );

    let expected: [(&str, f64, Option<&str>); 4] = [
        ("map@0.5:0.95", 0.412, None),
        ("ap@0.50:0.95", 42.3, None),
        ("map@0.50:0.95", 51.4, Some("%")),
        ("ar@0.5:0.95", 0.628, None),
    ];
    for (name, val, unit) in expected {
        let metric = processed
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing Cycle 28 IoU-range metric '{name}'"))?;
        assert_eq!(
            metric.unit.as_deref(),
            unit,
            "unexpected unit for Cycle 28 IoU-range metric '{name}'"
        );
        assert!(
            approx_eq(metric.value_f64.ok_or("missing finite value")?, val, 1e-6),
            "unexpected value for Cycle 28 IoU-range metric '{name}': {:?}",
            metric.value_f64
        );
    }

    let corrupted_keys = ["map@0.5", "ap@0.50", "map@0.50", "ar@0.5"];
    for corrupted in corrupted_keys {
        assert!(
            !processed
                .extracted_metrics
                .iter()
                .any(|m| m.name == corrupted),
            "unexpected corrupted 0.95 key '{corrupted}' in extracted metrics: {:?}",
            processed.extracted_metrics
        );
    }
    assert!(
        processed
            .extracted_metrics
            .iter()
            .all(|m| m.value_f64.is_none_or(|v| !approx_eq(v, 0.95, 1e-6))),
        "unexpected 0.95 value corruption in extracted metrics: {:?}",
        processed.extracted_metrics
    );

    let exp_id = register_experiment(&store, "exp_c28_iou_range", "c28_iou_range", 90_000)?;
    persist_processed_chunk(&store, &exp_id, 1, 90_001, &processed)?;
    store.record_metrics(&exp_id, 1, 90_001, &processed.extracted_metrics)?;

    let store_metrics = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: None,
        limit: 20,
    })?;
    assert_eq!(store_metrics.len(), 4);

    let bounded = worker.query_log_and_metrics_json(
        RequestId::new("req_c28_iou_range_metrics")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 28 IoU-range metrics response exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded.len()
    );
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    let data = parsed
        .data
        .ok_or("missing Cycle 28 IoU-range metrics data")?;
    assert_eq!(
        data.metrics.len(),
        4,
        "expected exact 4 persisted Cycle 28 IoU-range metrics, got: {:?}",
        data.metrics
    );
    for (name, val, unit) in expected {
        assert!(
            data.metrics.iter().any(|m| {
                m.name == name
                    && m.unit.as_deref() == unit
                    && m.value_f64.is_some_and(|v| approx_eq(v, val, 1e-6))
            }),
            "Cycle 28 IoU-range metric '{name}' missing from WorkerRuntime query: {:?}",
            data.metrics
        );
    }
    for corrupted in corrupted_keys {
        assert!(
            !data.metrics.iter().any(|m| m.name == corrupted),
            "corrupted 0.95 key '{corrupted}' leaked into WorkerRuntime metrics: {:?}",
            data.metrics
        );
    }

    Ok(())
}

#[test]
fn c28_hf_banner_hygiene_and_peft_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c28_hf_banner")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let raw = concat!(
        "[INFO|trainer.py:2128] 2026-12-31 09:10:05,240 >> ***** Running training *****\n",
        "[INFO|trainer.py:2129] 2026-12-31 09:10:05,241 >>   Num examples = 52,002\n",
        "[INFO|trainer.py:2130] 2026-12-31 09:10:05,242 >>   Num Epochs = 3\n",
        "[INFO|trainer.py:2131] 2026-12-31 09:10:05,243 >>   Instantaneous batch size per device = 4\n",
        "[INFO|trainer.py:2132] 2026-12-31 09:10:05,244 >>   Total train batch size (w. parallel, distributed & accumulation) = 32\n",
        "[INFO|trainer.py:2133] 2026-12-31 09:10:05,245 >>   Gradient Accumulation steps = 8\n",
        "[INFO|trainer.py:2134] 2026-12-31 09:10:05,246 >>   Total optimization steps = 4,875\n",
        "[INFO|trainer.py:2135] 2026-12-31 09:10:05,247 >>   Number of trainable parameters = 6,815,744\n",
        "  Num examples = 52,002\n",
        "  Num Epochs = 3\n",
        "  Instantaneous batch size per device = 4\n",
        "  Total train batch size (w. parallel, distributed & accumulation) = 32\n",
        "  Gradient Accumulation steps = 8\n",
        "  Total optimization steps = 4,875\n",
        "  Number of trainable parameters = 6,815,744\n",
        "trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.58%\n",
        "{'loss': 0.412, 'eval_f1': 0.894, 'learning_rate': 5e-5}\n",
    );

    let processed = processor.process_chunk(LogStream::Stdout, raw.as_bytes());
    assert!(!processed.has_fatal_trace);

    let forbidden = [
        "examples",
        "steps",
        "parameters",
        "batch_size",
        "size",
        "trainable_parameters",
        "num_examples",
        "num_epochs",
        "gradient_accumulation_steps",
        "total_optimization_steps",
    ];
    for bogus in forbidden {
        assert!(
            !processed.extracted_metrics.iter().any(|m| m.name == bogus),
            "HF Trainer startup banner leaked bogus metric '{bogus}': {:?}",
            processed.extracted_metrics
        );
    }

    let expected: [(&str, f64, Option<&str>, f64); 6] = [
        ("loss", 0.412, None, 1e-6),
        ("eval_f1", 0.894, None, 1e-6),
        ("learning_rate", 5e-5, None, 1e-10),
        ("trainable_params", 4_194_304.0, None, 1e-6),
        ("all_params", 6_742_609_920.0, None, 1e-3),
        ("trainable_pct", 0.58, Some("%"), 1e-6),
    ];
    assert_eq!(
        processed.extracted_metrics.len(),
        expected.len(),
        "unexpected metric count in Cycle 28 HF banner hygiene test: {:?}",
        processed.extracted_metrics
    );
    for (name, val, unit, tol) in expected {
        let metric = processed
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("missing expected Cycle 28 metric '{name}'"))?;
        assert_eq!(
            metric.unit.as_deref(),
            unit,
            "unexpected unit for Cycle 28 metric '{name}'"
        );
        assert!(
            approx_eq(metric.value_f64.ok_or("missing finite value")?, val, tol),
            "unexpected value for Cycle 28 metric '{name}': {:?}",
            metric.value_f64
        );
    }

    let exp_id = register_experiment(&store, "exp_c28_hf_banner", "c28_hf_banner", 91_000)?;
    persist_processed_chunk(&store, &exp_id, 1, 91_001, &processed)?;
    store.record_metrics(&exp_id, 1, 91_001, &processed.extracted_metrics)?;

    let bounded = worker.query_log_and_metrics_json(
        RequestId::new("req_c28_hf_banner_metrics")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 28 HF banner metrics response exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded.len()
    );
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    let data = parsed
        .data
        .ok_or("missing Cycle 28 HF banner metrics data")?;
    assert_eq!(
        data.metrics.len(),
        expected.len(),
        "unexpected persisted metric count in WorkerRuntime: {:?}",
        data.metrics
    );
    for (name, val, unit, tol) in expected {
        assert!(
            data.metrics.iter().any(|m| {
                m.name == name
                    && m.unit.as_deref() == unit
                    && m.value_f64.is_some_and(|v| approx_eq(v, val, tol))
            }),
            "Cycle 28 metric '{name}' missing from WorkerRuntime query: {:?}",
            data.metrics
        );
    }
    for bogus in forbidden {
        assert!(
            !data.metrics.iter().any(|m| m.name == bogus),
            "bogus HF banner metric '{bogus}' leaked into WorkerRuntime query: {:?}",
            data.metrics
        );
    }

    Ok(())
}

#[test]
fn c28_slurm_preempt_and_node_failure_parity_lock() -> Result<(), Box<dyn Error>> {
    let positives = [
        PositiveFatalCase {
            case_id: "c28_slurm_preempt_job_cancelled",
            stream: LogStream::Stderr,
            fatal_payload: "slurmstepd: error: *** JOB 98123 ON gpu04 CANCELLED AT 2026-12-31T09:10:00 DUE TO PREEMPTION ***",
            expected_sentinels: &["DUE TO PREEMPTION"],
        },
        PositiveFatalCase {
            case_id: "c28_slurm_node_failure_job_cancelled",
            stream: LogStream::Stderr,
            fatal_payload: "srun: error: node07: task 0: *** JOB 98124 CANCELLED DUE TO NODE FAILURE ***",
            expected_sentinels: &["DUE TO NODE FAILURE"],
        },
    ];
    let negatives = [
        NegativeBenignCase {
            case_id: "c28_slurmstepd_info_started",
            stream: LogStream::Stdout,
            payload: "slurmstepd: info: job step 98123.0 started",
        },
        NegativeBenignCase {
            case_id: "c28_preemption_policy_configured",
            stream: LogStream::Stdout,
            payload: "preemption policy configured",
        },
        NegativeBenignCase {
            case_id: "c28_node_failure_monitor_ready",
            stream: LogStream::Stdout,
            payload: "node failure monitor ready",
        },
    ];
    assert_c28_fatal_parity_batch("c28_slurm_preempt", 92_000, &positives, &negatives)
}

#[test]
fn c28_onnx_npm_fs_fatal_parity_lock() -> Result<(), Box<dyn Error>> {
    let positives = [
        PositiveFatalCase {
            case_id: "c28_onnxruntime_cuda_oom",
            stream: LogStream::Stderr,
            fatal_payload: "[E:onnxruntime:Default, cuda_call.cc:118] CUDA failure 2: out of memory",
            expected_sentinels: &[
                "[E:onnxruntime:Default, cuda_call.cc:118] CUDA failure 2: out of memory",
            ],
        },
        PositiveFatalCase {
            case_id: "c28_npm_err_eresolve",
            stream: LogStream::Stderr,
            fatal_payload: "npm ERR! code ERESOLVE",
            expected_sentinels: &["npm ERR! code ERESOLVE"],
        },
        PositiveFatalCase {
            case_id: "c28_npm_error_e404",
            stream: LogStream::Stderr,
            fatal_payload: "npm error code E404",
            expected_sentinels: &["npm error code E404"],
        },
        PositiveFatalCase {
            case_id: "c28_dns_name_resolution_error",
            stream: LogStream::Stderr,
            fatal_payload: "urllib3.exceptions.NameResolutionError: Temporary failure in name resolution",
            expected_sentinels: &["Temporary failure in name resolution"],
        },
        PositiveFatalCase {
            case_id: "c28_errno30_read_only_fs",
            stream: LogStream::Stderr,
            fatal_payload: "OSError: [Errno 30] Read-only file system: '/mnt/ckpt/model.pt'",
            expected_sentinels: &["Read-only file system"],
        },
    ];
    let negatives = [
        NegativeBenignCase {
            case_id: "c28_onnxruntime_info_session_ready",
            stream: LogStream::Stdout,
            payload: "[I:onnxruntime:Default] session ready",
        },
        NegativeBenignCase {
            case_id: "c28_npm_error_count_zero",
            stream: LogStream::Stdout,
            payload: "npm error_count=0",
        },
        NegativeBenignCase {
            case_id: "c28_name_resolution_cached",
            stream: LogStream::Stdout,
            payload: "name resolution cached",
        },
        NegativeBenignCase {
            case_id: "c28_read_only_mode_enabled",
            stream: LogStream::Stdout,
            payload: "read-only mode enabled",
        },
    ];
    assert_c28_fatal_parity_batch("c28_onnx_npm_fs", 93_000, &positives, &negatives)
}

fn assert_c29_fatal_parity_batch(
    label: &str,
    base_ts: i64,
    positives: &[PositiveFatalCase],
    negatives: &[NegativeBenignCase],
) -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new(label)?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    for (idx, case) in positives.iter().enumerate() {
        let raw = build_padded_fatal_chunk(case.fatal_payload);
        let processed = processor.process_chunk(case.stream, raw.as_bytes());
        assert!(
            processed.has_fatal_trace,
            "DeterministicLogProcessor missed Cycle 29 fatal case '{}'",
            case.case_id
        );
        assert!(
            processed.compacted_line_count >= 45,
            "Cycle 29 fatal case '{}' unexpectedly folded teardown lines: compacted_line_count={}",
            case.case_id,
            processed.compacted_line_count
        );

        let exp_id = register_experiment(
            &store,
            &format!("exp_{label}_pos_{idx:02}"),
            case.case_id,
            base_ts + i64::try_from(idx)?,
        )?;
        persist_processed_chunk(
            &store,
            &exp_id,
            1,
            base_ts + 100 + i64::try_from(idx)?,
            &processed,
        )?;

        let bounded = worker.query_log_and_metrics_json(
            RequestId::new(format!("req_{label}_pos_{idx:02}"))?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(
            bounded.len() <= MAX_ENVELOPE_BYTES,
            "Cycle 29 summary exceeded {MAX_ENVELOPE_BYTES} B for '{}': {} B",
            case.case_id,
            bounded.len()
        );
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(
            parsed.status,
            EnvelopeStatus::Ok,
            "summary query failed for Cycle 29 case '{}'",
            case.case_id
        );
        let summary = parsed
            .data
            .ok_or_else(|| format!("missing summary data for Cycle 29 case '{}'", case.case_id))?;
        assert!(
            summary.compression.has_fatal_trace,
            "summary.compression.has_fatal_trace was false for Cycle 29 case '{}'",
            case.case_id
        );
        for &sentinel in case.expected_sentinels {
            assert!(
                summary
                    .log_lines
                    .iter()
                    .any(|line| line.text.contains(sentinel)),
                "split-brain drift on Cycle 29 case '{}': expected sentinel {:?} in summary.log_lines={:?}",
                case.case_id,
                sentinel,
                summary.log_lines
            );
        }
    }

    for (idx, case) in negatives.iter().enumerate() {
        let raw = build_padded_negative_chunk(case.payload);
        let processed = processor.process_chunk(case.stream, raw.as_bytes());
        assert!(
            !processed.has_fatal_trace,
            "DeterministicLogProcessor false-positived Cycle 29 benign case '{}': {:?}",
            case.case_id, case.payload
        );
        assert!(
            processed.compacted_line_count >= 36,
            "Cycle 29 benign case '{}' unexpectedly folded teardown lines: compacted_line_count={}",
            case.case_id,
            processed.compacted_line_count
        );

        let exp_id = register_experiment(
            &store,
            &format!("exp_{label}_neg_{idx:02}"),
            case.case_id,
            base_ts + 500 + i64::try_from(idx)?,
        )?;
        persist_processed_chunk(
            &store,
            &exp_id,
            1,
            base_ts + 600 + i64::try_from(idx)?,
            &processed,
        )?;

        let bounded = worker.query_log_and_metrics_json(
            RequestId::new(format!("req_{label}_neg_{idx:02}"))?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(
            bounded.len() <= MAX_ENVELOPE_BYTES,
            "Cycle 29 anti-FP summary exceeded {MAX_ENVELOPE_BYTES} B for '{}': {} B",
            case.case_id,
            bounded.len()
        );
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        let summary = parsed.data.ok_or_else(|| {
            format!(
                "missing summary data for Cycle 29 benign case '{}'",
                case.case_id
            )
        })?;
        assert!(
            !summary.compression.has_fatal_trace,
            "summary.compression.has_fatal_trace false-positived Cycle 29 benign case '{}'",
            case.case_id
        );
        assert!(
            summary
                .log_lines
                .iter()
                .all(|line| !line.text.contains(case.payload)),
            "summary.rs promoted Cycle 29 benign case '{}' as fatal ahead of teardown lines: {:?}",
            case.case_id,
            summary.log_lines
        );
    }

    Ok(())
}

#[test]
fn c29_hf_logger_compaction_and_signal_preservation_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c29_hf_logger")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let mut raw = String::new();
    let startup_lines = [
        "[INFO|configuration_utils.py:728] 2026-12-31 09:10:01,123 >> loading configuration file config.json from cache at /root/.cache/huggingface/hub/models--meta-llama/config.json",
        "[INFO|configuration_utils.py:796] 2026-12-31 09:10:01,140 >> Model config LlamaConfig { architectures: [LlamaForCausalLM], hidden_size: 4096, num_hidden_layers: 32 }",
        "[INFO|tokenization_utils_base.py:2163] 2026-12-31 09:10:01,250 >> loading file tokenizer.model from cache at /root/.cache/huggingface/hub/models--meta-llama/tokenizer.model",
        "[INFO|tokenization_utils_base.py:2163] 2026-12-31 09:10:01,260 >> loading file tokenizer.json from cache at /root/.cache/huggingface/hub/models--meta-llama/tokenizer.json",
        "[INFO|tokenization_utils_base.py:2163] 2026-12-31 09:10:01,270 >> loading file added_tokens.json from cache at /root/.cache/huggingface/hub/models--meta-llama/added_tokens.json",
        "[INFO|tokenization_utils_base.py:2163] 2026-12-31 09:10:01,280 >> loading file special_tokens_map.json from cache at /root/.cache/huggingface/hub/models--meta-llama/special_tokens_map.json",
        "[INFO|tokenization_utils_base.py:2163] 2026-12-31 09:10:01,290 >> loading file tokenizer_config.json from cache at /root/.cache/huggingface/hub/models--meta-llama/tokenizer_config.json",
        "[INFO|modeling_utils.py:3474] 2026-12-31 09:10:02,100 >> loading weights file model.safetensors.index.json from cache at /root/.cache/huggingface/hub/models--meta-llama/model.safetensors.index.json",
        "[INFO|modeling_utils.py:3482] 2026-12-31 09:10:02,210 >> Instantiating LlamaForCausalLM model under default dtype torch.bfloat16.",
        "[INFO|modeling_utils.py:3501] 2026-12-31 09:10:02,320 >> Generate config GenerationConfig { bos_token_id: 128000, eos_token_id: 128001, pad_token_id: 128001 }",
        "[INFO|modeling_utils.py:4102] 2026-12-31 09:10:03,100 >> Loading checkpoint shard 1 of 4 from /root/.cache/huggingface/hub/models--meta-llama/model-00001-of-00004.safetensors",
        "[INFO|modeling_utils.py:4102] 2026-12-31 09:10:03,400 >> Loading checkpoint shard 2 of 4 from /root/.cache/huggingface/hub/models--meta-llama/model-00002-of-00004.safetensors",
        "[INFO|modeling_utils.py:4102] 2026-12-31 09:10:03,700 >> Loading checkpoint shard 3 of 4 from /root/.cache/huggingface/hub/models--meta-llama/model-00003-of-00004.safetensors",
        "[INFO|modeling_utils.py:4102] 2026-12-31 09:10:04,000 >> Loading checkpoint shard 4 of 4 from /root/.cache/huggingface/hub/models--meta-llama/model-00004-of-00004.safetensors",
        "[INFO|modeling_utils.py:4289] 2026-12-31 09:10:04,500 >> All model checkpoint weights were used when initializing LlamaForCausalLM.",
        "[INFO|trainer.py:665] 2026-12-31 09:10:05,000 >> Using auto half precision backend for bf16 training on cuda:0",
        "[INFO|trainer.py:2128] 2026-12-31 09:10:05,240 >> ***** Running training *****",
        "[INFO|trainer.py:2129] 2026-12-31 09:10:05,241 >>   Num examples = 52,002",
        "[INFO|trainer.py:2130] 2026-12-31 09:10:05,242 >>   Num Epochs = 3",
        "[INFO|trainer.py:2131] 2026-12-31 09:10:05,243 >>   Instantaneous batch size per device = 4",
        "[INFO|trainer.py:2132] 2026-12-31 09:10:05,244 >>   Total train batch size (w. parallel, distributed & accumulation) = 32",
        "[INFO|trainer.py:2133] 2026-12-31 09:10:05,245 >>   Gradient Accumulation steps = 8",
        "[INFO|trainer.py:2134] 2026-12-31 09:10:05,246 >>   Total optimization steps = 4,875",
        "[INFO|trainer.py:2135] 2026-12-31 09:10:05,247 >>   Number of trainable parameters = 6,815,744",
    ];
    for line in startup_lines {
        let _ = writeln!(raw, "{line}");
    }
    for shard in 1..=12usize {
        let _ = writeln!(
            raw,
            "[INFO|modeling_utils.py:4120] 2026-12-31 09:10:06,{shard:03} >> Moving adapter tensor shard {shard:02} onto device cuda:0 with pin_memory enabled"
        );
    }

    let metric_line = "[INFO|trainer.py:2200] 2026-12-31 09:12:00,000 >> {'loss': 0.412, 'learning_rate': 5e-5, 'epoch': 1.0}";
    let warning_line = "[WARNING|modeling_utils.py:4280] 2026-12-31 09:12:01,000 >> Some weights were not initialized";
    let fatal_line = "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB";
    let _ = writeln!(raw, "{metric_line}");
    let _ = writeln!(raw, "{warning_line}");
    let _ = writeln!(raw, "{fatal_line}");

    let processed = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        processed.raw_bytes as u64,
        processed.compacted_bytes as u64,
        processed.has_fatal_trace,
    );

    assert!(
        processed.has_fatal_trace,
        "DeterministicLogProcessor missed CUDA OOM fatal after HF logger stream"
    );
    assert!(
        stats.compression_ratio >= 0.78,
        "expected >= 0.78 compaction ratio on Cycle 29 HF logger startup stream, got {:.4} ({} -> {} B)\n{}",
        stats.compression_ratio,
        processed.raw_bytes,
        processed.compacted_bytes,
        processed.compacted_text
    );
    assert!(
        processed.compacted_text.contains("[repeated "),
        "expected HF logger info lines to fold into [repeated ...]: {}",
        processed.compacted_text
    );
    for preserved in [metric_line, warning_line, fatal_line] {
        assert!(
            processed
                .compacted_text
                .lines()
                .any(|line| line == preserved),
            "signal line missing from compacted text: expected {preserved:?} in {:?}",
            processed.compacted_text
        );
    }

    let loss_metric = processed
        .extracted_metrics
        .iter()
        .find(|m| m.name == "loss")
        .ok_or("missing loss metric from Cycle 29 HF logger trainer line")?;
    assert!(
        approx_eq(
            loss_metric.value_f64.ok_or("missing finite loss value")?,
            0.412,
            1e-6
        ),
        "unexpected loss value from HF logger stream: {:?}",
        loss_metric.value_f64
    );

    let exp_id = register_experiment(&store, "exp_c29_hf_logger", "c29_hf_logger", 94_000)?;
    persist_processed_chunk(&store, &exp_id, 1, 94_001, &processed)?;
    store.record_metrics(&exp_id, 1, 94_001, &processed.extracted_metrics)?;

    let bounded_tail = worker.query_log_and_metrics_json(
        RequestId::new("req_c29_hf_logger_tail")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Tail,
            query: None,
            stream: Some(LogStream::Stderr),
            metric_names: None,
            cursor: None,
            limit: Some(25),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_tail.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 29 HF logger tail exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_tail.len()
    );
    let parsed_tail: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_tail.as_str())?;
    assert_eq!(parsed_tail.status, EnvelopeStatus::Ok);
    let tail_data = parsed_tail
        .data
        .ok_or("missing Cycle 29 HF logger tail data")?;
    assert!(
        tail_data.compression.compression_ratio >= 0.78,
        "tail compression ratio dropped below 0.78: {:.4}",
        tail_data.compression.compression_ratio
    );
    for preserved in [metric_line, warning_line, fatal_line] {
        assert!(
            tail_data
                .log_lines
                .iter()
                .any(|line| line.text == preserved),
            "expected verbatim signal line {preserved:?} in WorkerRuntime tail: {:?}",
            tail_data.log_lines
        );
    }

    let bounded_metrics = worker.query_log_and_metrics_json(
        RequestId::new("req_c29_hf_logger_metrics")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: Some(vec!["loss".to_owned()]),
            cursor: None,
            limit: Some(10),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_metrics.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 29 HF logger metrics exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_metrics.len()
    );
    let parsed_metrics: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_metrics.as_str())?;
    assert_eq!(parsed_metrics.status, EnvelopeStatus::Ok);
    let metrics_data = parsed_metrics
        .data
        .ok_or("missing Cycle 29 HF logger metrics data")?;
    assert!(
        metrics_data
            .metrics
            .iter()
            .any(|m| m.name == "loss" && m.value_f64.is_some_and(|v| approx_eq(v, 0.412, 1e-6))),
        "loss=0.412 missing from WorkerRuntime metrics query: {:?}",
        metrics_data.metrics
    );

    let bounded_summary = worker.query_log_and_metrics_json(
        RequestId::new("req_c29_hf_logger_summary")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_summary.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 29 HF logger summary exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_summary.len()
    );
    let parsed_summary: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_summary.as_str())?;
    assert_eq!(parsed_summary.status, EnvelopeStatus::Ok);
    let summary_data = parsed_summary
        .data
        .ok_or("missing Cycle 29 HF logger summary data")?;
    assert!(
        summary_data.compression.has_fatal_trace,
        "Cycle 29 HF logger summary.compression.has_fatal_trace was false"
    );
    assert!(
        summary_data
            .log_lines
            .iter()
            .any(|line| line.text.contains("CUDA out of memory")),
        "CUDA out of memory missing from Cycle 29 HF logger summary.log_lines: {:?}",
        summary_data.log_lines
    );

    Ok(())
}

#[test]
fn c29_os_fatals_differential_parity_lock() -> Result<(), Box<dyn Error>> {
    let positives = [
        PositiveFatalCase {
            case_id: "c29_os_eaddrinuse",
            stream: LogStream::Stderr,
            fatal_payload: "OSError: [Errno 98] Address already in use",
            expected_sentinels: &["Address already in use"],
        },
        PositiveFatalCase {
            case_id: "c29_os_emfile",
            stream: LogStream::Stderr,
            fatal_payload: "OSError: [Errno 24] Too many open files",
            expected_sentinels: &["Too many open files"],
        },
        PositiveFatalCase {
            case_id: "c29_os_enomem",
            stream: LogStream::Stderr,
            fatal_payload: "OSError: [Errno 12] Cannot allocate memory",
            expected_sentinels: &["Cannot allocate memory"],
        },
        PositiveFatalCase {
            case_id: "c29_os_sigill",
            stream: LogStream::Stderr,
            fatal_payload: "Illegal instruction (core dumped)",
            expected_sentinels: &["Illegal instruction (core dumped)"],
        },
        PositiveFatalCase {
            case_id: "c29_os_econnreset",
            stream: LogStream::Stderr,
            fatal_payload: "ConnectionResetError: [Errno 104] Connection reset by peer",
            expected_sentinels: &["Connection reset by peer"],
        },
    ];
    let negatives = [
        NegativeBenignCase {
            case_id: "c29_zero_open_files",
            stream: LogStream::Stdout,
            payload: "0 open files",
        },
        NegativeBenignCase {
            case_id: "c29_instruction_count",
            stream: LogStream::Stdout,
            payload: "instruction count: 42",
        },
        NegativeBenignCase {
            case_id: "c29_peer_connected",
            stream: LogStream::Stdout,
            payload: "peer connected",
        },
        NegativeBenignCase {
            case_id: "c29_allocated_memory",
            stream: LogStream::Stdout,
            payload: "allocated memory: 12 GB",
        },
    ];
    assert_c29_fatal_parity_batch("c29_os_fatals", 95_000, &positives, &negatives)
}

#[test]
fn c29_lander_parity_npm_and_slurm_preempt_lock() -> Result<(), Box<dyn Error>> {
    let positives = [
        PositiveFatalCase {
            case_id: "c29_lander_npm_err_lower",
            stream: LogStream::Stderr,
            fatal_payload: "npm err! missing script: build",
            expected_sentinels: &["npm err! missing script: build"],
        },
        PositiveFatalCase {
            case_id: "c29_lander_slurmstepd_preempted",
            stream: LogStream::Stderr,
            fatal_payload: "slurmstepd: job 42 preempted by higher priority partition",
            expected_sentinels: &["job 42 preempted by higher priority partition"],
        },
    ];
    let negatives = [
        NegativeBenignCase {
            case_id: "c29_lander_npm_err_info_antifp",
            stream: LogStream::Stdout,
            payload: "INFO npm err! telemetry check passed",
        },
        NegativeBenignCase {
            case_id: "c29_lander_slurmstepd_info_antifp",
            stream: LogStream::Stdout,
            payload: "slurmstepd: info: job 42 completed normally",
        },
    ];
    assert_c29_fatal_parity_batch("c29_lander_parity", 96_000, &positives, &negatives)
}

fn assert_c30_fatal_parity_batch(
    label: &str,
    base_ts: i64,
    positives: &[PositiveFatalCase],
    negatives: &[NegativeBenignCase],
) -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new(label)?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    for (idx, case) in positives.iter().enumerate() {
        let raw = build_padded_fatal_chunk(case.fatal_payload);
        let processed = processor.process_chunk(case.stream, raw.as_bytes());
        assert!(
            processed.has_fatal_trace,
            "DeterministicLogProcessor missed Cycle 30 fatal case '{}'",
            case.case_id
        );
        assert!(
            processed.compacted_line_count >= 45,
            "Cycle 30 fatal case '{}' unexpectedly folded teardown lines: compacted_line_count={}",
            case.case_id,
            processed.compacted_line_count
        );

        let exp_id = register_experiment(
            &store,
            &format!("exp_{label}_pos_{idx:02}"),
            case.case_id,
            base_ts + i64::try_from(idx)?,
        )?;
        persist_processed_chunk(
            &store,
            &exp_id,
            1,
            base_ts + 100 + i64::try_from(idx)?,
            &processed,
        )?;

        let bounded = worker.query_log_and_metrics_json(
            RequestId::new(format!("req_{label}_pos_{idx:02}"))?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(
            bounded.len() <= MAX_ENVELOPE_BYTES,
            "Cycle 30 summary exceeded {MAX_ENVELOPE_BYTES} B for '{}': {} B",
            case.case_id,
            bounded.len()
        );
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(
            parsed.status,
            EnvelopeStatus::Ok,
            "summary query failed for Cycle 30 case '{}'",
            case.case_id
        );
        let summary = parsed
            .data
            .ok_or_else(|| format!("missing summary data for Cycle 30 case '{}'", case.case_id))?;
        assert!(
            summary.compression.has_fatal_trace,
            "summary.compression.has_fatal_trace was false for Cycle 30 case '{}'",
            case.case_id
        );
        for &sentinel in case.expected_sentinels {
            assert!(
                summary
                    .log_lines
                    .iter()
                    .any(|line| line.text.contains(sentinel)),
                "split-brain drift on Cycle 30 case '{}': expected sentinel {:?} in summary.log_lines={:?}",
                case.case_id,
                sentinel,
                summary.log_lines
            );
        }
    }

    for (idx, case) in negatives.iter().enumerate() {
        let raw = build_padded_negative_chunk(case.payload);
        let processed = processor.process_chunk(case.stream, raw.as_bytes());
        assert!(
            !processed.has_fatal_trace,
            "DeterministicLogProcessor false-positived Cycle 30 benign case '{}': {:?}",
            case.case_id, case.payload
        );
        assert!(
            processed.compacted_line_count >= 36,
            "Cycle 30 benign case '{}' unexpectedly folded teardown lines: compacted_line_count={}",
            case.case_id,
            processed.compacted_line_count
        );

        let exp_id = register_experiment(
            &store,
            &format!("exp_{label}_neg_{idx:02}"),
            case.case_id,
            base_ts + 500 + i64::try_from(idx)?,
        )?;
        persist_processed_chunk(
            &store,
            &exp_id,
            1,
            base_ts + 600 + i64::try_from(idx)?,
            &processed,
        )?;

        let bounded = worker.query_log_and_metrics_json(
            RequestId::new(format!("req_{label}_neg_{idx:02}"))?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(
            bounded.len() <= MAX_ENVELOPE_BYTES,
            "Cycle 30 anti-FP summary exceeded {MAX_ENVELOPE_BYTES} B for '{}': {} B",
            case.case_id,
            bounded.len()
        );
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        let summary = parsed.data.ok_or_else(|| {
            format!(
                "missing summary data for Cycle 30 benign case '{}'",
                case.case_id
            )
        })?;
        assert!(
            !summary.compression.has_fatal_trace,
            "summary.compression.has_fatal_trace false-positived Cycle 30 benign case '{}'",
            case.case_id
        );
        assert!(
            summary
                .log_lines
                .iter()
                .all(|line| !line.text.contains(case.payload)),
            "summary.rs promoted Cycle 30 benign case '{}' as fatal ahead of teardown lines: {:?}",
            case.case_id,
            summary.log_lines
        );
    }

    Ok(())
}

#[test]
fn c30_pt23_cpp_compaction_and_error_preservation_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c30_pt23_cpp")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let mut raw = String::new();
    for rank in 0..8usize {
        let _ = writeln!(
            raw,
            "[I1231 09:10:01.00000{rank} ProcessGroupNCCL.cpp:915] [Rank {rank}] ProcessGroupNCCL initialization options: size: 8, global rank: {rank}, TIMEOUT(ms): 1800000"
        );
        let _ = writeln!(
            raw,
            "[I1231 09:10:01.00001{rank} ProcessGroupNCCL.cpp:1022] [Rank {rank}] ProcessGroupNCCL created with device cuda:{rank} on host gpu01"
        );
        let _ = writeln!(
            raw,
            "[W1231 09:10:02.00000{rank} socket.cpp:697] [c10d] The client socket has failed to connect to [gpu01]:29500 (errno: 111 - Connection refused)."
        );
    }
    let fatal_line = "[E1231 09:10:05.123456 ProcessGroupNCCL.cpp:1538] [Rank 3] Caught collective operation error on device 3";
    let _ = writeln!(raw, "{fatal_line}");

    let processed = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        processed.raw_bytes as u64,
        processed.compacted_bytes as u64,
        processed.has_fatal_trace,
    );

    assert!(
        processed.has_fatal_trace,
        "DeterministicLogProcessor missed [E1231 ... ProcessGroupNCCL.cpp:1538] fatal"
    );
    assert!(
        stats.compression_ratio >= 0.82,
        "expected >= 0.82 compaction ratio on Cycle 30 PT 2.3+ C++ startup stream, got {:.4} ({} -> {} B)\n{}",
        stats.compression_ratio,
        processed.raw_bytes,
        processed.compacted_bytes,
        processed.compacted_text
    );
    assert!(
        processed.compacted_text.contains("[repeated "),
        "expected PT 2.3+ C++ startup stream to fold into [repeated ...]: {}",
        processed.compacted_text
    );
    assert!(
        processed
            .compacted_text
            .lines()
            .any(|line| line == fatal_line),
        "fatal error line missing from compacted text: expected {fatal_line:?} in {:?}",
        processed.compacted_text
    );

    let exp_id = register_experiment(&store, "exp_c30_pt23_cpp", "c30_pt23_cpp", 97_000)?;
    persist_processed_chunk(&store, &exp_id, 1, 97_001, &processed)?;

    let bounded_tail = worker.query_log_and_metrics_json(
        RequestId::new("req_c30_pt23_cpp_tail")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Tail,
            query: None,
            stream: Some(LogStream::Stderr),
            metric_names: None,
            cursor: None,
            limit: Some(25),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_tail.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 30 PT 2.3+ tail exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_tail.len()
    );
    let parsed_tail: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_tail.as_str())?;
    assert_eq!(parsed_tail.status, EnvelopeStatus::Ok);
    let tail_data = parsed_tail
        .data
        .ok_or("missing Cycle 30 PT 2.3+ tail data")?;
    assert!(
        tail_data.compression.compression_ratio >= 0.82,
        "tail compression ratio dropped below 0.82: {:.4}",
        tail_data.compression.compression_ratio
    );
    assert!(
        tail_data.compression.has_fatal_trace,
        "Cycle 30 PT 2.3+ tail.compression.has_fatal_trace was false"
    );
    assert!(
        tail_data
            .log_lines
            .iter()
            .any(|line| line.text == fatal_line),
        "expected verbatim [E1231 ... ProcessGroupNCCL.cpp:1538] in WorkerRuntime tail: {:?}",
        tail_data.log_lines
    );

    let bounded_summary = worker.query_log_and_metrics_json(
        RequestId::new("req_c30_pt23_cpp_summary")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_summary.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 30 PT 2.3+ summary exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_summary.len()
    );
    let parsed_summary: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_summary.as_str())?;
    assert_eq!(parsed_summary.status, EnvelopeStatus::Ok);
    let summary_data = parsed_summary
        .data
        .ok_or("missing Cycle 30 PT 2.3+ summary data")?;
    assert!(
        summary_data.compression.has_fatal_trace,
        "Cycle 30 PT 2.3+ summary.compression.has_fatal_trace was false"
    );
    assert!(
        summary_data
            .log_lines
            .iter()
            .any(|line| line.text == fatal_line),
        "expected verbatim [E1231 ... ProcessGroupNCCL.cpp:1538] in WorkerRuntime summary.log_lines: {:?}",
        summary_data.log_lines
    );

    Ok(())
}

#[test]
fn c30_sacrebleu_v1_and_grad_norm_metrics_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c30_sacrebleu_v1")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let chunk1_raw = concat!(
        "BLEU+case.mixed+numrefs.1+smooth.exp+tok.13a+version.1.5.1 = 34.81 67.2/42.1/28.9/20.4 (BP = 0.985, ratio = 0.985)\n",
        "Grad Norm: inf\n",
    );
    let chunk2_raw = concat!("Grad Norm: 1.24\n", "Gradient Norm = 0.85\n");

    let processed1 = processor.process_chunk(LogStream::Stdout, chunk1_raw.as_bytes());
    let processed2 = processor.process_chunk(LogStream::Stdout, chunk2_raw.as_bytes());
    assert!(!processed1.has_fatal_trace);
    assert!(!processed2.has_fatal_trace);

    let bleu = processed1
        .extracted_metrics
        .iter()
        .find(|m| m.name == "bleu")
        .ok_or("missing bleu from Cycle 30 SacreBLEU v1 signature line")?;
    assert!(
        approx_eq(
            bleu.value_f64.ok_or("missing finite bleu value")?,
            34.81,
            1e-6
        ),
        "unexpected SacreBLEU v1 bleu value: {:?}",
        bleu.value_f64
    );
    assert_eq!(bleu.special_value, None);
    assert!(!bleu.is_anomaly);

    let grad_norm_inf = processed1
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm")
        .ok_or("missing grad_norm from Grad Norm: inf")?;
    assert_eq!(grad_norm_inf.value_f64, None);
    assert_eq!(
        grad_norm_inf.special_value,
        Some(MetricSpecialValue::PosInf)
    );
    assert!(grad_norm_inf.is_anomaly);

    let grad_norm_finite = processed2
        .extracted_metrics
        .iter()
        .find(|m| m.name == "grad_norm")
        .ok_or("missing grad_norm from Grad Norm: 1.24")?;
    assert!(approx_eq(
        grad_norm_finite
            .value_f64
            .ok_or("missing finite grad_norm value")?,
        1.24,
        1e-6
    ));
    assert_eq!(grad_norm_finite.special_value, None);
    assert!(!grad_norm_finite.is_anomaly);

    let gradient_norm = processed2
        .extracted_metrics
        .iter()
        .find(|m| m.name == "gradient_norm")
        .ok_or("missing gradient_norm from Gradient Norm = 0.85")?;
    assert!(approx_eq(
        gradient_norm
            .value_f64
            .ok_or("missing finite gradient_norm value")?,
        0.85,
        1e-6
    ));
    assert_eq!(gradient_norm.special_value, None);
    assert!(!gradient_norm.is_anomaly);

    assert!(
        processed1
            .extracted_metrics
            .iter()
            .chain(processed2.extracted_metrics.iter())
            .all(|m| m.name != "norm"),
        "unexpected bare norm false-positive metric emitted: chunk1={:?}, chunk2={:?}",
        processed1.extracted_metrics,
        processed2.extracted_metrics
    );

    let exp_id = register_experiment(&store, "exp_c30_sacrebleu_v1", "c30_sacrebleu_v1", 98_000)?;
    persist_processed_chunk(&store, &exp_id, 1, 98_001, &processed1)?;
    store.record_metrics(&exp_id, 1, 98_001, &processed1.extracted_metrics)?;
    persist_processed_chunk(&store, &exp_id, 2, 98_002, &processed2)?;
    store.record_metrics(&exp_id, 2, 98_002, &processed2.extracted_metrics)?;

    let store_metrics = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: None,
        limit: 20,
    })?;
    assert!(
        store_metrics.iter().all(|m| m.name != "norm"),
        "bare norm leaked into SQLite store metrics: {store_metrics:?}"
    );
    assert!(
        store_metrics
            .iter()
            .any(|m| m.name == "bleu" && m.value_f64.is_some_and(|v| approx_eq(v, 34.81, 1e-6))),
        "bleu=34.81 missing from SQLite store metrics: {store_metrics:?}"
    );
    assert!(
        store_metrics.iter().any(|m| {
            m.name == "grad_norm"
                && m.value_f64.is_none()
                && m.special_value == Some(MetricSpecialValue::PosInf)
                && m.is_anomaly
        }),
        "grad_norm=pos_inf anomaly missing from SQLite store metrics: {store_metrics:?}"
    );
    assert!(
        store_metrics.iter().any(|m| {
            m.name == "grad_norm"
                && m.value_f64.is_some_and(|v| approx_eq(v, 1.24, 1e-6))
                && m.special_value.is_none()
                && !m.is_anomaly
        }),
        "grad_norm=1.24 missing from SQLite store metrics: {store_metrics:?}"
    );
    assert!(
        store_metrics.iter().any(|m| {
            m.name == "gradient_norm"
                && m.value_f64.is_some_and(|v| approx_eq(v, 0.85, 1e-6))
                && m.special_value.is_none()
                && !m.is_anomaly
        }),
        "gradient_norm=0.85 missing from SQLite store metrics: {store_metrics:?}"
    );

    let bounded_metrics = worker.query_log_and_metrics_json(
        RequestId::new("req_c30_sacrebleu_v1_metrics")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_metrics.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 30 SacreBLEU/grad_norm metrics exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_metrics.len()
    );
    let parsed_metrics: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_metrics.as_str())?;
    assert_eq!(parsed_metrics.status, EnvelopeStatus::Ok);
    let metrics_data = parsed_metrics
        .data
        .ok_or("missing Cycle 30 SacreBLEU/grad_norm metrics data")?;
    assert!(
        metrics_data.anomalies_detected >= 1,
        "expected anomalies_detected >= 1 for Grad Norm: inf, got {}",
        metrics_data.anomalies_detected
    );
    assert!(
        metrics_data.metrics.iter().all(|m| m.name != "norm"),
        "bare norm leaked into WorkerRuntime metrics: {:?}",
        metrics_data.metrics
    );
    assert!(
        metrics_data
            .metrics
            .iter()
            .any(|m| m.name == "bleu" && m.value_f64.is_some_and(|v| approx_eq(v, 34.81, 1e-6))),
        "bleu=34.81 missing from WorkerRuntime metrics: {:?}",
        metrics_data.metrics
    );
    assert!(
        metrics_data.metrics.iter().any(|m| {
            m.name == "grad_norm"
                && m.value_f64.is_none()
                && m.special_value == Some(MetricSpecialValue::PosInf)
                && m.is_anomaly
        }),
        "grad_norm=pos_inf anomaly missing from WorkerRuntime metrics: {:?}",
        metrics_data.metrics
    );
    assert!(
        metrics_data.metrics.iter().any(|m| {
            m.name == "grad_norm"
                && m.value_f64.is_some_and(|v| approx_eq(v, 1.24, 1e-6))
                && m.special_value.is_none()
                && !m.is_anomaly
        }),
        "grad_norm=1.24 missing from WorkerRuntime metrics: {:?}",
        metrics_data.metrics
    );
    assert!(
        metrics_data.metrics.iter().any(|m| {
            m.name == "gradient_norm"
                && m.value_f64.is_some_and(|v| approx_eq(v, 0.85, 1e-6))
                && m.special_value.is_none()
                && !m.is_anomaly
        }),
        "gradient_norm=0.85 missing from WorkerRuntime metrics: {:?}",
        metrics_data.metrics
    );

    Ok(())
}

#[test]
fn c30_cuda_abi_fatals_differential_parity_lock() -> Result<(), Box<dyn Error>> {
    let positives = [
        PositiveFatalCase {
            case_id: "c30_abi_glibcxx_import_error",
            stream: LogStream::Stderr,
            fatal_payload: "ImportError: /lib/x86_64-linux-gnu/libstdc++.so.6: version 'GLIBCXX_3.4.30' not found",
            expected_sentinels: &["version 'GLIBCXX_3.4.30' not found"],
        },
        PositiveFatalCase {
            case_id: "c30_abi_glibc_backtick_not_found",
            stream: LogStream::Stderr,
            fatal_payload: "/lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.34' not found (required by _ext.so)",
            expected_sentinels: &["version `GLIBC_2.34' not found"],
        },
        PositiveFatalCase {
            case_id: "c30_abi_undefined_symbol_import_error",
            stream: LogStream::Stderr,
            fatal_payload: "ImportError: /opt/venv/lib/python3.11/site-packages/_C.so: undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb",
            expected_sentinels: &[
                "undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb",
            ],
        },
        PositiveFatalCase {
            case_id: "c30_abi_undefined_symbol_bare",
            stream: LogStream::Stderr,
            fatal_payload: "/opt/venv/lib/python3.11/site-packages/flash_attn_2_cuda.so: undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb",
            expected_sentinels: &[
                "undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb",
            ],
        },
        PositiveFatalCase {
            case_id: "c30_nccl_unhandled_system_error",
            stream: LogStream::Stderr,
            fatal_payload: "NCCL WARN Call to connect returned Connection refused, unhandled system error",
            expected_sentinels: &["unhandled system error"],
        },
        PositiveFatalCase {
            case_id: "c30_nccl_unhandled_cuda_error",
            stream: LogStream::Stderr,
            fatal_payload: "NCCL WARN Call to connect returned Connection refused, unhandled cuda error",
            expected_sentinels: &["unhandled cuda error"],
        },
        PositiveFatalCase {
            case_id: "c30_cuda_illegal_memory_access",
            stream: LogStream::Stderr,
            fatal_payload: "CUDA error: an illegal memory access was encountered",
            expected_sentinels: &["an illegal memory access was encountered"],
        },
        PositiveFatalCase {
            case_id: "c30_cuda_illegal_memory_access_bare",
            stream: LogStream::Stderr,
            fatal_payload: "CUDA kernel failure: an illegal memory access was encountered",
            expected_sentinels: &["an illegal memory access was encountered"],
        },
        PositiveFatalCase {
            case_id: "c30_cuda_device_side_assert",
            stream: LogStream::Stderr,
            fatal_payload: "CUDA error: device-side assert triggered",
            expected_sentinels: &["device-side assert triggered"],
        },
        PositiveFatalCase {
            case_id: "c30_cuda_device_side_assert_bare",
            stream: LogStream::Stderr,
            fatal_payload: "CUDA kernel failure: device-side assert triggered",
            expected_sentinels: &["device-side assert triggered"],
        },
        PositiveFatalCase {
            case_id: "c30_python_system_exit_2",
            stream: LogStream::Stderr,
            fatal_payload: "SystemExit: 2",
            expected_sentinels: &["SystemExit: 2"],
        },
        PositiveFatalCase {
            case_id: "c30_python_rank0_system_exit_1",
            stream: LogStream::Stderr,
            fatal_payload: "[rank0]: SystemExit: 1",
            expected_sentinels: &["SystemExit: 1"],
        },
    ];
    let negatives = [
        NegativeBenignCase {
            case_id: "c30_glibcxx_available",
            stream: LogStream::Stdout,
            payload: "GLIBCXX_3.4.30 available",
        },
        NegativeBenignCase {
            case_id: "c30_zero_undefined_symbols",
            stream: LogStream::Stdout,
            payload: "0 undefined symbols",
        },
        NegativeBenignCase {
            case_id: "c30_memory_access_latency",
            stream: LogStream::Stdout,
            payload: "memory access latency: 12ns",
        },
        NegativeBenignCase {
            case_id: "c30_catching_system_exit",
            stream: LogStream::Stdout,
            payload: "catching SystemExit cleanly in test harness",
        },
        NegativeBenignCase {
            case_id: "c30_system_exit_handler",
            stream: LogStream::Stdout,
            payload: "SystemExitHandler initialized",
        },
    ];
    assert_c30_fatal_parity_batch("c30_cuda_abi_fatals", 99_000, &positives, &negatives)
}

fn assert_c31_fatal_parity_batch(
    label: &str,
    base_ts: i64,
    positives: &[PositiveFatalCase],
    negatives: &[NegativeBenignCase],
) -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new(label)?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    for (idx, case) in positives.iter().enumerate() {
        let raw = build_padded_fatal_chunk(case.fatal_payload);
        let processed = processor.process_chunk(case.stream, raw.as_bytes());
        assert!(
            processed.has_fatal_trace,
            "DeterministicLogProcessor missed Cycle 31 fatal case '{}'",
            case.case_id
        );
        assert!(
            processed.compacted_line_count >= 45,
            "Cycle 31 fatal case '{}' unexpectedly folded teardown lines: compacted_line_count={}",
            case.case_id,
            processed.compacted_line_count
        );

        let exp_id = register_experiment(
            &store,
            &format!("exp_{label}_pos_{idx:02}"),
            case.case_id,
            base_ts + i64::try_from(idx)?,
        )?;
        persist_processed_chunk(
            &store,
            &exp_id,
            1,
            base_ts + 100 + i64::try_from(idx)?,
            &processed,
        )?;

        let bounded = worker.query_log_and_metrics_json(
            RequestId::new(format!("req_{label}_pos_{idx:02}"))?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(
            bounded.len() <= MAX_ENVELOPE_BYTES,
            "Cycle 31 summary exceeded {MAX_ENVELOPE_BYTES} B for '{}': {} B",
            case.case_id,
            bounded.len()
        );
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(
            parsed.status,
            EnvelopeStatus::Ok,
            "summary query failed for Cycle 31 case '{}'",
            case.case_id
        );
        let summary = parsed
            .data
            .ok_or_else(|| format!("missing summary data for Cycle 31 case '{}'", case.case_id))?;
        assert!(
            summary.compression.has_fatal_trace,
            "summary.compression.has_fatal_trace was false for Cycle 31 case '{}'",
            case.case_id
        );
        for &sentinel in case.expected_sentinels {
            assert!(
                summary
                    .log_lines
                    .iter()
                    .any(|line| line.text.contains(sentinel)),
                "split-brain drift on Cycle 31 case '{}': expected sentinel {:?} in summary.log_lines={:?}",
                case.case_id,
                sentinel,
                summary.log_lines
            );
        }
    }

    for (idx, case) in negatives.iter().enumerate() {
        let raw = build_padded_negative_chunk(case.payload);
        let processed = processor.process_chunk(case.stream, raw.as_bytes());
        assert!(
            !processed.has_fatal_trace,
            "DeterministicLogProcessor false-positived Cycle 31 benign case '{}': {:?}",
            case.case_id, case.payload
        );
        assert!(
            processed.compacted_line_count >= 36,
            "Cycle 31 benign case '{}' unexpectedly folded teardown lines: compacted_line_count={}",
            case.case_id,
            processed.compacted_line_count
        );

        let exp_id = register_experiment(
            &store,
            &format!("exp_{label}_neg_{idx:02}"),
            case.case_id,
            base_ts + 500 + i64::try_from(idx)?,
        )?;
        persist_processed_chunk(
            &store,
            &exp_id,
            1,
            base_ts + 600 + i64::try_from(idx)?,
            &processed,
        )?;

        let bounded = worker.query_log_and_metrics_json(
            RequestId::new(format!("req_{label}_neg_{idx:02}"))?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(
            bounded.len() <= MAX_ENVELOPE_BYTES,
            "Cycle 31 anti-FP summary exceeded {MAX_ENVELOPE_BYTES} B for '{}': {} B",
            case.case_id,
            bounded.len()
        );
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        let summary = parsed.data.ok_or_else(|| {
            format!(
                "missing summary data for Cycle 31 benign case '{}'",
                case.case_id
            )
        })?;
        assert!(
            !summary.compression.has_fatal_trace,
            "summary.compression.has_fatal_trace false-positived Cycle 31 benign case '{}'",
            case.case_id
        );
        assert!(
            summary
                .log_lines
                .iter()
                .all(|line| !line.text.contains(case.payload)),
            "summary.rs promoted Cycle 31 benign case '{}' as fatal ahead of teardown lines: {:?}",
            case.case_id,
            summary.log_lines
        );
    }

    Ok(())
}

#[test]
fn c31_nccl_info_antifp_differential_parity_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c31_nccl_info_antifp")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let benign_nccl_line = "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL initialization options: size: 8";
    let mut raw_same_stream = String::with_capacity(2048);
    raw_same_stream.push_str(benign_nccl_line);
    raw_same_stream.push('\n');
    for token in TEARDOWN_TOKENS {
        let _ = writeln!(raw_same_stream, "INFO completed_stage_{token} ok");
    }

    let processed_same_stream =
        processor.process_chunk(LogStream::Stderr, raw_same_stream.as_bytes());
    assert!(
        !processed_same_stream.has_fatal_trace,
        "DeterministicLogProcessor false-positived benign ProcessGroupNCCL info line"
    );
    assert!(
        processed_same_stream.compacted_line_count >= 36,
        "benign INFO completed_stage_* lines unexpectedly folded: compacted_line_count={}",
        processed_same_stream.compacted_line_count
    );

    let exp_same = register_experiment(
        &store,
        "exp_c31_nccl_info_antifp_same",
        "c31_nccl_info_antifp_same",
        101_000,
    )?;
    persist_processed_chunk(&store, &exp_same, 1, 101_001, &processed_same_stream)?;

    let bounded_same = worker.query_log_and_metrics_json(
        RequestId::new("req_c31_nccl_info_antifp_same")?,
        LogAndMetricsInput {
            exp_id: exp_same,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_same.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 31 NCCL info anti-FP summary exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_same.len()
    );
    let parsed_same: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_same.as_str())?;
    assert_eq!(parsed_same.status, EnvelopeStatus::Ok);
    let summary_same = parsed_same
        .data
        .ok_or("missing Cycle 31 NCCL info anti-FP summary data")?;
    assert!(
        !summary_same.compression.has_fatal_trace,
        "summary.compression.has_fatal_trace false-positived benign ProcessGroupNCCL info line"
    );
    assert!(
        summary_same
            .log_lines
            .iter()
            .all(|line| !line.text.contains("ProcessGroupNCCL.cpp:915")),
        "benign [I1231 ... ProcessGroupNCCL.cpp:915] line was promoted in summary.log_lines: {:?}",
        summary_same.log_lines
    );

    let processed_stderr_only = processor.process_chunk(
        LogStream::Stderr,
        format!("{benign_nccl_line}\n").as_bytes(),
    );
    assert!(!processed_stderr_only.has_fatal_trace);
    let mut raw_stdout_tail = String::with_capacity(1536);
    for token in TEARDOWN_TOKENS {
        let _ = writeln!(raw_stdout_tail, "INFO completed_stage_{token} ok");
    }
    let processed_stdout_tail =
        processor.process_chunk(LogStream::Stdout, raw_stdout_tail.as_bytes());
    assert!(!processed_stdout_tail.has_fatal_trace);
    assert!(processed_stdout_tail.compacted_line_count >= 35);

    let exp_split = register_experiment(
        &store,
        "exp_c31_nccl_info_antifp_split",
        "c31_nccl_info_antifp_split",
        101_010,
    )?;
    persist_processed_chunk(&store, &exp_split, 1, 101_011, &processed_stderr_only)?;
    persist_processed_chunk(&store, &exp_split, 2, 101_012, &processed_stdout_tail)?;

    let bounded_split = worker.query_log_and_metrics_json(
        RequestId::new("req_c31_nccl_info_antifp_split")?,
        LogAndMetricsInput {
            exp_id: exp_split,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_split.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 31 dual-stream NCCL info anti-FP summary exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_split.len()
    );
    let parsed_split: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_split.as_str())?;
    assert_eq!(parsed_split.status, EnvelopeStatus::Ok);
    let summary_split = parsed_split
        .data
        .ok_or("missing Cycle 31 dual-stream NCCL info anti-FP summary data")?;
    assert!(!summary_split.compression.has_fatal_trace);
    assert!(
        summary_split
            .log_lines
            .iter()
            .all(|line| !line.text.contains("ProcessGroupNCCL.cpp:915")),
        "benign [I1231 ... ProcessGroupNCCL.cpp:915] line on stderr was promoted ahead of stdout tail: {:?}",
        summary_split.log_lines
    );

    let fatal_nccl_line = "[E1231 09:10:05.123456 ProcessGroupNCCL.cpp:1538] [Rank 3] Caught collective operation error on device 3";
    let raw_fatal = build_padded_fatal_chunk(fatal_nccl_line);
    let processed_fatal = processor.process_chunk(LogStream::Stderr, raw_fatal.as_bytes());
    assert!(
        processed_fatal.has_fatal_trace,
        "DeterministicLogProcessor missed real [E1231 ... ProcessGroupNCCL.cpp:1538] fatal"
    );
    assert!(
        processed_fatal.compacted_line_count >= 45,
        "real NCCL fatal case unexpectedly folded teardown lines: compacted_line_count={}",
        processed_fatal.compacted_line_count
    );

    let exp_fatal = register_experiment(
        &store,
        "exp_c31_nccl_error_fatal",
        "c31_nccl_error_fatal",
        101_020,
    )?;
    persist_processed_chunk(&store, &exp_fatal, 1, 101_021, &processed_fatal)?;

    let bounded_fatal = worker.query_log_and_metrics_json(
        RequestId::new("req_c31_nccl_error_fatal")?,
        LogAndMetricsInput {
            exp_id: exp_fatal,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_fatal.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 31 NCCL error summary exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_fatal.len()
    );
    let parsed_fatal: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_fatal.as_str())?;
    assert_eq!(parsed_fatal.status, EnvelopeStatus::Ok);
    let summary_fatal = parsed_fatal
        .data
        .ok_or("missing Cycle 31 NCCL error summary data")?;
    assert!(
        summary_fatal.compression.has_fatal_trace,
        "summary.compression.has_fatal_trace was false for real [E1231 ... ProcessGroupNCCL.cpp:1538] fatal"
    );
    assert!(
        summary_fatal
            .log_lines
            .iter()
            .any(|line| line.text.contains(fatal_nccl_line)),
        "real [E1231 ... ProcessGroupNCCL.cpp:1538] fatal missing from summary.log_lines: {:?}",
        summary_fatal.log_lines
    );

    Ok(())
}

#[test]
fn c31_split_metrics_zero_collision_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c31_split_metrics")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let split_raw = concat!(
        "Val BLEU-4: 34.81\n",
        "Test ROUGE-L: 41.52\n",
        "Val mAP@0.5:0.95: 0.395\n",
        "Test mAP@0.5:0.95: 0.412\n",
    );
    let processed = processor.process_chunk(LogStream::Stdout, split_raw.as_bytes());
    assert!(!processed.has_fatal_trace);

    let expected: [(&str, f64); 4] = [
        ("val_bleu_4", 34.81),
        ("test_rouge_l", 41.52),
        ("val_map@0.5:0.95", 0.395),
        ("test_map@0.5:0.95", 0.412),
    ];
    assert_eq!(
        processed.extracted_metrics.len(),
        expected.len(),
        "unexpected metric count or collision in Cycle 31 split metrics: {:?}",
        processed.extracted_metrics
    );
    for (name, exp_val) in expected {
        let metric = processed
            .extracted_metrics
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| {
                format!(
                    "missing Cycle 31 split metric {name}: {:?}",
                    processed.extracted_metrics
                )
            })?;
        assert!(
            approx_eq(metric.value_f64.ok_or("finite value")?, exp_val, 1e-6),
            "Cycle 31 split metric {name}: expected {exp_val}, got {:?}",
            metric.value_f64
        );
    }
    for bare in ["bleu-4", "rouge-l", "map@0.5:0.95"] {
        assert!(
            processed.extracted_metrics.iter().all(|m| m.name != bare),
            "bare metric {bare} leaked into DeterministicLogProcessor output: {:?}",
            processed.extracted_metrics
        );
    }

    let exp_id = register_experiment(
        &store,
        "exp_c31_split_metrics",
        "c31_split_metrics",
        102_000,
    )?;
    persist_processed_chunk(&store, &exp_id, 1, 102_001, &processed)?;
    store.record_metrics(&exp_id, 1, 102_001, &processed.extracted_metrics)?;

    let store_metrics = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: None,
        limit: 20,
    })?;
    assert_eq!(store_metrics.len(), expected.len());
    for (name, exp_val) in expected {
        assert!(
            store_metrics
                .iter()
                .any(|m| m.name == name && m.value_f64.is_some_and(|v| approx_eq(v, exp_val, 1e-6))),
            "Cycle 31 split metric {name}={exp_val} missing from SQLite store: {store_metrics:?}"
        );
    }
    for bare in ["bleu-4", "rouge-l", "map@0.5:0.95"] {
        assert!(
            store_metrics.iter().all(|m| m.name != bare),
            "bare metric {bare} leaked into SQLite store: {store_metrics:?}"
        );
    }

    let bounded_metrics = worker.query_log_and_metrics_json(
        RequestId::new("req_c31_split_metrics")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_metrics.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 31 split metrics envelope exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_metrics.len()
    );
    let parsed_metrics: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_metrics.as_str())?;
    assert_eq!(parsed_metrics.status, EnvelopeStatus::Ok);
    let metrics_data = parsed_metrics
        .data
        .ok_or("missing Cycle 31 split metrics data")?;
    assert_eq!(metrics_data.metrics.len(), expected.len());
    for (name, exp_val) in expected {
        assert!(
            metrics_data
                .metrics
                .iter()
                .any(|m| m.name == name && m.value_f64.is_some_and(|v| approx_eq(v, exp_val, 1e-6))),
            "Cycle 31 split metric {name}={exp_val} missing from WorkerRuntime metrics: {:?}",
            metrics_data.metrics
        );
    }
    for bare in ["bleu-4", "rouge-l", "map@0.5:0.95"] {
        assert!(
            metrics_data.metrics.iter().all(|m| m.name != bare),
            "bare metric {bare} leaked into WorkerRuntime metrics: {:?}",
            metrics_data.metrics
        );
    }

    let antifp_raw = "INFO BLEU-4: 1.0\nWARNING ROUGE-L: 2.0\nERROR mAP@0.5:0.95: 0.5\n";
    let antifp_processed = processor.process_chunk(LogStream::Stdout, antifp_raw.as_bytes());
    assert!(!antifp_processed.has_fatal_trace);
    for forbidden in ["info_bleu_4", "warning_rouge_l", "error_map@0.5:0.95"] {
        assert!(
            antifp_processed
                .extracted_metrics
                .iter()
                .all(|m| m.name != forbidden),
            "forbidden-lead split metric {forbidden} leaked from anti-FP lines: {:?}",
            antifp_processed.extracted_metrics
        );
    }

    let exp_antifp = register_experiment(
        &store,
        "exp_c31_split_metrics_antifp",
        "c31_split_metrics_antifp",
        102_010,
    )?;
    persist_processed_chunk(&store, &exp_antifp, 1, 102_011, &antifp_processed)?;
    store.record_metrics(&exp_antifp, 1, 102_011, &antifp_processed.extracted_metrics)?;

    let bounded_antifp = worker.query_log_and_metrics_json(
        RequestId::new("req_c31_split_metrics_antifp")?,
        LogAndMetricsInput {
            exp_id: exp_antifp,
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded_antifp.len() <= MAX_ENVELOPE_BYTES);
    let parsed_antifp: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_antifp.as_str())?;
    assert_eq!(parsed_antifp.status, EnvelopeStatus::Ok);
    let antifp_data = parsed_antifp
        .data
        .ok_or("missing Cycle 31 split metrics anti-FP data")?;
    for forbidden in ["info_bleu_4", "warning_rouge_l", "error_map@0.5:0.95"] {
        assert!(
            antifp_data.metrics.iter().all(|m| m.name != forbidden),
            "forbidden-lead split metric {forbidden} leaked into WorkerRuntime metrics: {:?}",
            antifp_data.metrics
        );
    }

    Ok(())
}

#[test]
fn c31_s3_mamba_compaction_and_fatal_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("c31_s3_mamba")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_worker(ws.path(), store.clone())?;
    let processor = DeterministicLogProcessor::new();

    let mut raw = String::new();
    for idx in 0..18usize {
        let _ = writeln!(
            raw,
            "download: s3://paper-datasets/imagenet/shard_{idx:04}.tar to data/shard_{idx:04}.tar"
        );
    }
    let mamba_rows = [
        "  + pytorch          2.4.0    py3.12_cuda12.1    conda-forge/linux-64   1.4 GB",
        "  + torchvision      0.19.0   py312_cu121        conda-forge/linux-64   7.2 MB",
        "  + numpy            1.26.4   py312h0510_0       conda-forge/linux-64   6.8 MB",
        "  + scipy            1.13.1   py312h1234_0       conda-forge/linux-64   15.4 MB",
        "  + transformers     4.44.2   pyhd8ed1ab_0       conda-forge/linux-64   3.1 MB",
        "  + accelerate       0.33.0   pyhd8ed1ab_0       conda-forge/linux-64   210 KB",
        "  + datasets         2.21.0   pyhd8ed1ab_0       conda-forge/linux-64   490 KB",
        "  + einops           0.8.0    pyhd8ed1ab_0       conda-forge/linux-64   54 KB",
        "  + triton           3.0.0    py312h9999_0       conda-forge/linux-64   204 MB",
        "  + flash-attn       2.6.3    py312_cu121        conda-forge/linux-64   112 MB",
    ];
    for row in mamba_rows {
        raw.push_str(row);
        raw.push('\n');
    }
    let fatal_line = "RuntimeError: Found no NVIDIA driver on your system";
    raw.push_str(fatal_line);
    raw.push('\n');

    let processed = processor.process_chunk(LogStream::Stderr, raw.as_bytes());
    let stats = CompressionStats::from_totals(
        processed.raw_bytes as u64,
        processed.compacted_bytes as u64,
        processed.has_fatal_trace,
    );
    assert!(
        processed.has_fatal_trace,
        "DeterministicLogProcessor missed RuntimeError: Found no NVIDIA driver on your system"
    );
    assert!(
        stats.compression_ratio >= 0.80,
        "expected >= 0.80 compaction ratio on Cycle 31 S3+mamba stream, got {:.4} ({} -> {} B)\n{}",
        stats.compression_ratio,
        processed.raw_bytes,
        processed.compacted_bytes,
        processed.compacted_text
    );
    assert!(
        processed.compacted_text.contains("[repeated 17x]"),
        "expected 18 S3 shard sync lines to fold into [repeated 17x]:\n{}",
        processed.compacted_text
    );
    assert!(
        processed.compacted_text.contains("[repeated 7x]"),
        "expected mamba transaction rows ahead of pre-fatal context to fold into [repeated 7x]:\n{}",
        processed.compacted_text
    );
    assert!(
        processed
            .compacted_text
            .lines()
            .any(|line| line == fatal_line),
        "fatal line missing verbatim from compacted text:\n{}",
        processed.compacted_text
    );

    let exp_id = register_experiment(&store, "exp_c31_s3_mamba", "c31_s3_mamba", 103_000)?;
    persist_processed_chunk(&store, &exp_id, 1, 103_001, &processed)?;

    let bounded_tail = worker.query_log_and_metrics_json(
        RequestId::new("req_c31_s3_mamba_tail")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Tail,
            query: None,
            stream: Some(LogStream::Stderr),
            metric_names: None,
            cursor: None,
            limit: Some(25),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_tail.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 31 S3+mamba tail exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_tail.len()
    );
    let parsed_tail: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_tail.as_str())?;
    assert_eq!(parsed_tail.status, EnvelopeStatus::Ok);
    let tail_data = parsed_tail
        .data
        .ok_or("missing Cycle 31 S3+mamba tail data")?;
    assert!(
        tail_data.compression.compression_ratio >= 0.80,
        "tail compression ratio dropped below 0.80: {:.4}",
        tail_data.compression.compression_ratio
    );
    assert!(
        tail_data.compression.has_fatal_trace,
        "Cycle 31 S3+mamba tail.compression.has_fatal_trace was false"
    );
    assert!(
        tail_data
            .log_lines
            .iter()
            .any(|line| line.text == fatal_line),
        "fatal line missing verbatim in WorkerRuntime tail: {:?}",
        tail_data.log_lines
    );

    let bounded_summary = worker.query_log_and_metrics_json(
        RequestId::new("req_c31_s3_mamba_summary")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        bounded_summary.len() <= MAX_ENVELOPE_BYTES,
        "Cycle 31 S3+mamba summary exceeded {MAX_ENVELOPE_BYTES} B: {} B",
        bounded_summary.len()
    );
    let parsed_summary: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_summary.as_str())?;
    assert_eq!(parsed_summary.status, EnvelopeStatus::Ok);
    let summary_data = parsed_summary
        .data
        .ok_or("missing Cycle 31 S3+mamba summary data")?;
    assert!(
        summary_data.compression.has_fatal_trace,
        "Cycle 31 S3+mamba summary.compression.has_fatal_trace was false"
    );
    assert!(
        summary_data
            .log_lines
            .iter()
            .any(|line| line.text == fatal_line),
        "fatal line missing verbatim in WorkerRuntime summary.log_lines: {:?}",
        summary_data.log_lines
    );

    let diff_lines = [
        "+ fn foo(a: i32, b: i32)",
        "+ fn bar(a: i32, b: i32)",
        "+ fn baz(a: i32, b: i32)",
        "+ fn qux(a: i32, b: i32)",
    ];
    let diff_raw = format!("{}\n", diff_lines.join("\n"));
    let diff_processed = processor.process_chunk(LogStream::Stdout, diff_raw.as_bytes());
    assert!(!diff_processed.has_fatal_trace);
    assert!(
        !diff_processed.compacted_text.contains("[repeated "),
        "unified diff lines were falsely folded as mamba rows:\n{}",
        diff_processed.compacted_text
    );
    for diff_line in diff_lines {
        assert!(
            diff_processed
                .compacted_text
                .lines()
                .any(|line| line == diff_line),
            "unified diff line {diff_line:?} was not preserved verbatim:\n{}",
            diff_processed.compacted_text
        );
    }

    let exp_diff = register_experiment(
        &store,
        "exp_c31_s3_mamba_diff_antifp",
        "c31_s3_mamba_diff_antifp",
        103_010,
    )?;
    persist_processed_chunk(&store, &exp_diff, 1, 103_011, &diff_processed)?;

    let bounded_diff_tail = worker.query_log_and_metrics_json(
        RequestId::new("req_c31_s3_mamba_diff_antifp_tail")?,
        LogAndMetricsInput {
            exp_id: exp_diff,
            mode: LogQueryMode::Tail,
            query: None,
            stream: Some(LogStream::Stdout),
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded_diff_tail.len() <= MAX_ENVELOPE_BYTES);
    let parsed_diff_tail: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_diff_tail.as_str())?;
    assert_eq!(parsed_diff_tail.status, EnvelopeStatus::Ok);
    let diff_tail_data = parsed_diff_tail
        .data
        .ok_or("missing Cycle 31 unified diff anti-FP tail data")?;
    assert!(
        diff_tail_data
            .log_lines
            .iter()
            .any(|line| line.text == "+ fn foo(a: i32, b: i32)"),
        "unified diff line '+ fn foo(a: i32, b: i32)' missing from WorkerRuntime tail: {:?}",
        diff_tail_data.log_lines
    );

    Ok(())
}

#[test]
fn c31_gpu_hf_429_kb_fatals_differential_parity_lock() -> Result<(), Box<dyn Error>> {
    let positives = [
        PositiveFatalCase {
            case_id: "c31_cuda_driver_insufficient",
            stream: LogStream::Stderr,
            fatal_payload: "RuntimeError: CUDA driver version is insufficient for CUDA runtime version",
            expected_sentinels: &["CUDA driver version is insufficient for CUDA runtime version"],
        },
        PositiveFatalCase {
            case_id: "c31_no_nvidia_driver",
            stream: LogStream::Stderr,
            fatal_payload: "RuntimeError: Found no NVIDIA driver on your system",
            expected_sentinels: &["Found no NVIDIA driver on your system"],
        },
        PositiveFatalCase {
            case_id: "c31_hf_gated_repo_401",
            stream: LogStream::Stderr,
            fatal_payload: "GatedRepoError: 401 Client Error: Cannot access gated repo for url https://huggingface.co/meta-llama/Llama-3-8B",
            expected_sentinels: &["Cannot access gated repo for url"],
        },
        PositiveFatalCase {
            case_id: "c31_http_429_too_many_requests",
            stream: LogStream::Stderr,
            fatal_payload: "HTTPError: 429 Too Many Requests",
            expected_sentinels: &["429 Too Many Requests"],
        },
        PositiveFatalCase {
            case_id: "c31_python_keyboard_interrupt_bare",
            stream: LogStream::Stderr,
            fatal_payload: "KeyboardInterrupt",
            expected_sentinels: &["KeyboardInterrupt"],
        },
        PositiveFatalCase {
            case_id: "c31_python_keyboard_interrupt_rank0",
            stream: LogStream::Stderr,
            fatal_payload: "[rank0]: KeyboardInterrupt: user abort",
            expected_sentinels: &["KeyboardInterrupt: user abort"],
        },
    ];
    let negatives = [
        NegativeBenignCase {
            case_id: "c31_nvidia_driver_version",
            stream: LogStream::Stdout,
            payload: "nvidia driver version: 550.54",
        },
        NegativeBenignCase {
            case_id: "c31_gated_attention_layer",
            stream: LogStream::Stdout,
            payload: "gated attention layer",
        },
        NegativeBenignCase {
            case_id: "c31_zero_requests",
            stream: LogStream::Stdout,
            payload: "0 requests",
        },
        NegativeBenignCase {
            case_id: "c31_catching_keyboard_interrupt",
            stream: LogStream::Stdout,
            payload: "catching KeyboardInterrupt cleanly",
        },
        NegativeBenignCase {
            case_id: "c31_keyboard_interrupt_handler",
            stream: LogStream::Stdout,
            payload: "KeyboardInterruptHandler ready",
        },
    ];
    assert_c31_fatal_parity_batch("c31_gpu_hf_429_kb", 104_000, &positives, &negatives)
}

#[test]
fn phase_a_tools_schema_and_artifact_query_mode_parity_lock() -> Result<(), Box<dyn Error>> {
    let tools = siftrun_mcp::schema::build_tool_catalog()?;
    assert_eq!(tools.len(), 4);
    let names: Vec<&str> = tools.iter().map(|tool| tool.name.as_ref()).collect();
    assert_eq!(
        names,
        vec![
            "workspace_status",
            "exp_submit",
            "exp_control",
            "log_and_metrics",
        ]
    );
    let serialized = serde_json::to_string(&rmcp::model::ListToolsResult::with_all_items(tools))?;
    assert!(
        serialized.len() <= siftrun_mcp::schema::MAX_TOOLS_LIST_BYTES,
        "tools/list serialized bytes {} exceeded {}B",
        serialized.len(),
        siftrun_mcp::schema::MAX_TOOLS_LIST_BYTES
    );
    assert_eq!(siftrun_mcp::schema::MAX_TOOLS_LIST_BYTES, 5_200);
    assert!(serialized.contains("include_artifacts_tree"));
    assert!(serialized.contains("include_gpu_live"));
    assert!(serialized.contains("capture_artifacts"));
    assert!(serialized.contains("guard"));
    assert!(serialized.contains("gpu_policy"));
    assert!(serialized.contains("queue"));
    assert!(serialized.contains("artifacts"));
    assert!(serialized.contains("compare"));
    assert!(serialized.contains("compare_exp_ids"));
    assert!(serialized.contains("external_runs"));
    assert!(!serialized.contains("$defs"));
    let mode: LogQueryMode = serde_json::from_str("\"artifacts\"")?;
    assert_eq!(mode, LogQueryMode::Artifacts);
    let cmp_mode: LogQueryMode = serde_json::from_str("\"compare\"")?;
    assert_eq!(cmp_mode, LogQueryMode::Compare);
    let mut submit = ExpSubmitInput {
        name: "phase_a_parity".to_owned(),
        command: vec!["python".to_owned(), "train.py".to_owned()],
        cwd_rel: None,
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: None,
        run_audit: Some(false),
        idempotency_key: None,
        wait_secs: None,
        capture_artifacts: Some(siftrun_core::CaptureArtifactsSpec {
            globs: vec!["**/*.json".to_owned()],
            max_entries: Some(8),
        }),
        guard: None,
        gpu_policy: None,
    };
    submit.validate()?;
    submit.capture_artifacts = Some(siftrun_core::CaptureArtifactsSpec {
        globs: vec![String::new()],
        max_entries: None,
    });
    assert!(submit.validate().is_err());
    Ok(())
}

#[derive(Default)]
struct ParityInMemoryState {
    experiments: HashMap<ExperimentId, ExperimentRecord>,
    events: HashMap<ExperimentId, Vec<ExperimentEventRecord>>,
    metrics: HashMap<ExperimentId, Vec<MetricRecord>>,
    artifacts: Vec<(ExperimentId, ArtifactEntry, i64, u64)>,
    run_lineages: BTreeMap<ExperimentId, siftrun_core::RunLineage>,
    experiment_guards: HashMap<ExperimentId, siftrun_core::EarlyStopGuard>,
    gpu_policies: HashMap<ExperimentId, siftrun_core::GpuPolicy>,
    next_event_id: i64,
    next_metric_id: i64,
    next_artifact_id: u64,
}

struct InMemoryStore {
    state: Mutex<ParityInMemoryState>,
}

impl InMemoryStore {
    fn new() -> Self {
        Self {
            state: Mutex::new(ParityInMemoryState {
                next_event_id: 1,
                next_metric_id: 1,
                next_artifact_id: 1,
                ..ParityInMemoryState::default()
            }),
        }
    }
}

fn lock_parity_store(
    mutex: &Mutex<ParityInMemoryState>,
) -> std::sync::MutexGuard<'_, ParityInMemoryState> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

impl ExperimentStore for InMemoryStore {
    fn ensure_workspace(&self, _record: &WorkspaceRecord) -> Result<(), CoreError> {
        Ok(())
    }

    fn create_experiment(&self, exp: &NewExperiment) -> Result<ExperimentRecord, CoreError> {
        let mut guard = lock_parity_store(&self.state);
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
        _workspace_id: &WorkspaceId,
        _key: &str,
    ) -> Result<Option<ExperimentRecord>, CoreError> {
        Ok(None)
    }

    fn get_experiment(&self, exp_id: &ExperimentId) -> Result<Option<ExperimentRecord>, CoreError> {
        let guard = lock_parity_store(&self.state);
        Ok(guard.experiments.get(exp_id).cloned())
    }

    fn list_experiments(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<ExperimentBrief>, CoreError> {
        let guard = lock_parity_store(&self.state);
        let mut items: Vec<ExperimentBrief> = guard
            .experiments
            .values()
            .filter(|record| &record.workspace_id == workspace_id)
            .map(|record| ExperimentBrief {
                exp_id: record.exp_id.clone(),
                name: record.name.clone(),
                status: record.status,
                exit_code: record.exit_code,
                updated_at_ms: record.updated_at_ms,
            })
            .collect();
        items.sort_by(|left, right| {
            right
                .updated_at_ms
                .cmp(&left.updated_at_ms)
                .then_with(|| right.exp_id.as_str().cmp(left.exp_id.as_str()))
        });
        items.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        Ok(items)
    }

    fn transition_status(
        &self,
        transition: &StatusTransition,
    ) -> Result<ExperimentRecord, CoreError> {
        let mut guard = lock_parity_store(&self.state);
        let current = guard
            .experiments
            .get(&transition.exp_id)
            .cloned()
            .ok_or_else(|| {
                CoreError::NotFound(format!("experiment not found: {}", transition.exp_id))
            })?;
        if current.status != transition.expected_from
            || !current.status.can_transition_to(transition.to_status)
        {
            return Err(CoreError::InvalidStateTransition {
                from: transition.expected_from.as_str().to_owned(),
                to: transition.to_status.as_str().to_owned(),
                reason: "illegal state transition".to_owned(),
            });
        }
        let updated = {
            let record = guard
                .experiments
                .get_mut(&transition.exp_id)
                .ok_or_else(|| {
                    CoreError::NotFound(format!("experiment not found: {}", transition.exp_id))
                })?;
            record.status = transition.to_status;
            if transition.exit_code.is_some() {
                record.exit_code = transition.exit_code;
            }
            if transition.os_pid.is_some() {
                record.os_pid = transition.os_pid;
            }
            if transition.to_status == ExperimentStatus::Running && record.started_at_ms.is_none() {
                record.started_at_ms = Some(transition.now_ms);
            }
            if transition.to_status.is_terminal() {
                record.finished_at_ms = Some(transition.now_ms);
            }
            if transition.to_status == ExperimentStatus::Orphaned {
                record.recovery_count = record.recovery_count.saturating_add(1);
            }
            record.updated_at_ms = transition.now_ms;
            record.clone()
        };
        let event_id = guard.next_event_id;
        guard.next_event_id += 1;
        let events = guard.events.entry(transition.exp_id.clone()).or_default();
        let next_seq = u64::try_from(events.len()).unwrap_or(0).saturating_add(1);
        events.push(ExperimentEventRecord {
            event_id,
            exp_id: transition.exp_id.clone(),
            seq: next_seq,
            from_status: Some(current.status),
            to_status: transition.to_status,
            reason: transition.reason.clone(),
            created_at_ms: transition.now_ms,
        });
        Ok(updated)
    }

    fn set_experiment_pid(
        &self,
        _exp_id: &ExperimentId,
        _os_pid: u32,
        _now_ms: i64,
    ) -> Result<(), CoreError> {
        Ok(())
    }

    fn list_experiment_events(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Vec<ExperimentEventRecord>, CoreError> {
        let guard = lock_parity_store(&self.state);
        Ok(guard.events.get(exp_id).cloned().unwrap_or_default())
    }

    fn append_log_chunk(&self, _chunk: &NewLogChunk) -> Result<LogChunkRecord, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn search_logs_fts(
        &self,
        _exp_id: &ExperimentId,
        _query: &str,
        _stream: Option<LogStream>,
        _after_seq: Option<u64>,
        _limit: u32,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn list_log_chunks(
        &self,
        _exp_id: &ExperimentId,
        _stream: Option<LogStream>,
        _after_seq: Option<u64>,
        _limit: u32,
        _tail: bool,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn log_compression_stats(&self, _exp_id: &ExperimentId) -> Result<CompressionStats, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn record_metrics(
        &self,
        exp_id: &ExperimentId,
        source_seq: u64,
        recorded_at_ms: i64,
        metrics: &[ExtractedMetric],
    ) -> Result<(), CoreError> {
        let mut guard = lock_parity_store(&self.state);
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
        let guard = lock_parity_store(&self.state);
        let max_items = usize::try_from(query.limit).unwrap_or(usize::MAX);
        let mut items: Vec<MetricRecord> = guard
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
        items.truncate(max_items);
        Ok(items)
    }

    fn record_audit(
        &self,
        _exp_id: &ExperimentId,
        _summary: &AuditSummary,
        _created_at_ms: i64,
    ) -> Result<(), CoreError> {
        Ok(())
    }

    fn get_latest_audit(&self, _exp_id: &ExperimentId) -> Result<Option<AuditSummary>, CoreError> {
        Ok(None)
    }

    fn mark_stale_running_as_orphaned(
        &self,
        _workspace_id: &WorkspaceId,
        _exp_id: Option<&ExperimentId>,
        _reason: &str,
        _now_ms: i64,
    ) -> Result<Vec<ExperimentId>, CoreError> {
        Ok(Vec::new())
    }

    fn workspace_counts(
        &self,
        _workspace_id: &WorkspaceId,
    ) -> Result<siftrun_core::StatusCounts, CoreError> {
        Ok(siftrun_core::StatusCounts::default())
    }

    fn record_run_artifacts(
        &self,
        exp_id: &ExperimentId,
        entries: &[ArtifactEntry],
        now_ms: i64,
    ) -> Result<(), CoreError> {
        let mut guard = lock_parity_store(&self.state);
        for entry in entries {
            let mut stored = entry.clone();
            stored.normalize_and_cap()?;
            stored.validate()?;
            if !stored.is_text {
                stored.text_excerpt = None;
            }
            let existing = guard.artifacts.iter().position(|(id, item, _, _)| {
                id == exp_id
                    && item.path_rel == stored.path_rel
                    && item.change_kind == stored.change_kind
            });
            if let Some(index) = existing {
                guard.artifacts[index].1 = stored;
                guard.artifacts[index].2 = now_ms;
            } else {
                let artifact_id = guard.next_artifact_id;
                guard.next_artifact_id += 1;
                guard
                    .artifacts
                    .push((exp_id.clone(), stored, now_ms, artifact_id));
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
        let guard = lock_parity_store(&self.state);
        let mut items: Vec<&(ExperimentId, ArtifactEntry, i64, u64)> = guard
            .artifacts
            .iter()
            .filter(|(id, _, _, _)| id == exp_id)
            .collect();
        items.sort_by(|left, right| {
            right
                .2
                .cmp(&left.2)
                .then_with(|| left.1.path_rel.cmp(&right.1.path_rel))
                .then_with(|| right.3.cmp(&left.3))
        });
        items.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        Ok(items
            .into_iter()
            .map(|(_, entry, _, _)| entry.clone())
            .collect())
    }

    fn record_run_lineage(&self, lineage: &siftrun_core::RunLineage) -> Result<(), CoreError> {
        lineage.validate()?;
        let mut guard = lock_parity_store(&self.state);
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

    fn get_run_lineage(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Option<siftrun_core::RunLineage>, CoreError> {
        let guard = lock_parity_store(&self.state);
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
        let guard = lock_parity_store(&self.state);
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
        guard: Option<&siftrun_core::EarlyStopGuard>,
    ) -> Result<(), CoreError> {
        if let Some(g) = guard {
            g.validate()?;
        }
        let mut state = lock_parity_store(&self.state);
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
    ) -> Result<Option<siftrun_core::EarlyStopGuard>, CoreError> {
        let state = lock_parity_store(&self.state);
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
        policy: Option<&siftrun_core::GpuPolicy>,
    ) -> Result<(), CoreError> {
        if let Some(p) = policy {
            p.validate()?;
        }
        let mut guard = lock_parity_store(&self.state);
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
    ) -> Result<Option<siftrun_core::GpuPolicy>, CoreError> {
        let guard = lock_parity_store(&self.state);
        if !guard.experiments.contains_key(exp_id) {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        }
        Ok(guard.gpu_policies.get(exp_id).copied())
    }
}

fn seed_parity_brief_store<S: ExperimentStore>(
    store: &S,
    workspace_id: &WorkspaceId,
) -> Result<(), Box<dyn Error>> {
    store.ensure_workspace(&WorkspaceRecord {
        workspace_id: workspace_id.clone(),
        root_path: ".".to_owned(),
        config_version: siftrun_core::CONFIG_SCHEMA_VERSION,
        created_at_ms: 1,
        updated_at_ms: 1,
    })?;
    let create =
        |exp_raw: &str, name: &str, created_at_ms: i64| -> Result<ExperimentId, CoreError> {
            let exp_id = ExperimentId::new(exp_raw)?;
            store.create_experiment(&NewExperiment {
                exp_id: exp_id.clone(),
                workspace_id: workspace_id.clone(),
                name: name.to_owned(),
                idempotency_key: None,
                command: vec!["python".to_owned(), "train.py".to_owned()],
                cwd_rel: ".".to_owned(),
                env: BTreeMap::new(),
                target: ExecTargetSpec::Local,
                timeout_secs: 60,
                attempt_number: 1,
                parent_exp_id: None,
                created_at_ms,
            })?;
            Ok(exp_id)
        };
    let finish = |exp_id: &ExperimentId,
                  status: ExperimentStatus,
                  exit_code: Option<i32>,
                  running_at_ms: i64,
                  finished_at_ms: i64,
                  reason: &str|
     -> Result<(), CoreError> {
        store.transition_status(&StatusTransition {
            exp_id: exp_id.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Running,
            reason: "started".to_owned(),
            exit_code: None,
            os_pid: None,
            now_ms: running_at_ms,
        })?;
        store.transition_status(&StatusTransition {
            exp_id: exp_id.clone(),
            expected_from: ExperimentStatus::Running,
            to_status: status,
            reason: reason.to_owned(),
            exit_code,
            os_pid: None,
            now_ms: finished_at_ms,
        })?;
        Ok(())
    };

    let exp_ok_1 = create("exp_parity_ok_1", "train_ok", 1_000)?;
    finish(
        &exp_ok_1,
        ExperimentStatus::Succeeded,
        Some(0),
        1_100,
        1_200,
        "completed_zero_exit",
    )?;
    store.record_metrics(
        &exp_ok_1,
        1,
        1_250,
        &[
            ExtractedMetric::from_f64("loss", Some(1), None, 0.45, None, false),
            ExtractedMetric::from_f64("loss", Some(2), None, 0.2118, None, false),
            ExtractedMetric::from_f64("accuracy", Some(2), None, 0.9, None, false),
            ExtractedMetric::from_f64("f1", Some(2), None, 0.85, None, false),
            ExtractedMetric::from_f64("loss", Some(3), None, f64::NAN, None, true),
        ],
    )?;
    let alpha_entry = ArtifactEntry {
        path_rel: "checkpoints/model.pt".to_owned(),
        change_kind: ArtifactChangeKind::Created,
        size_bytes: 1_024,
        sha256: None,
        mtime_ms: Some(1_200),
        is_text: false,
        text_excerpt: None,
    };
    let png_entry = ArtifactEntry {
        path_rel: "samples/sample.png".to_owned(),
        change_kind: ArtifactChangeKind::Created,
        size_bytes: 256,
        sha256: None,
        mtime_ms: Some(1_200),
        is_text: false,
        text_excerpt: None,
    };
    let log_entry = ArtifactEntry {
        path_rel: "logs/train.log".to_owned(),
        change_kind: ArtifactChangeKind::Present,
        size_bytes: 128,
        sha256: None,
        mtime_ms: Some(1_200),
        is_text: true,
        text_excerpt: Some("epoch done".to_owned()),
    };
    store.record_run_artifacts(&exp_ok_1, &[alpha_entry, png_entry, log_entry], 1_200)?;

    let exp_ok_2 = create("exp_parity_ok_2", "train_ok2", 2_000)?;
    finish(
        &exp_ok_2,
        ExperimentStatus::Succeeded,
        Some(0),
        2_100,
        2_200,
        "completed_zero_exit",
    )?;
    store.record_metrics(
        &exp_ok_2,
        1,
        2_250,
        &[ExtractedMetric::from_f64(
            "f1",
            Some(1),
            None,
            0.93,
            None,
            false,
        )],
    )?;

    let exp_fail_open = create("exp_parity_fail_open", "boom", 3_000)?;
    finish(
        &exp_fail_open,
        ExperimentStatus::Failed,
        Some(1),
        3_100,
        3_200,
        "non_zero_exit:1",
    )?;

    let exp_fail_superseded = create("exp_parity_fail_old", "retry_name", 4_000)?;
    finish(
        &exp_fail_superseded,
        ExperimentStatus::Failed,
        Some(1),
        4_100,
        4_200,
        "audit_failed",
    )?;
    let exp_ok_supersedes = create("exp_parity_ok_new", "retry_name", 5_000)?;
    finish(
        &exp_ok_supersedes,
        ExperimentStatus::Succeeded,
        Some(0),
        5_100,
        5_200,
        "completed_zero_exit",
    )?;
    store.record_metrics(
        &exp_ok_supersedes,
        1,
        5_250,
        &[ExtractedMetric::from_f64(
            "f1",
            Some(1),
            None,
            0.77,
            None,
            false,
        )],
    )?;

    let exp_ok_earlier = create("exp_parity_after_ok_earlier", "after_ok", 6_000)?;
    finish(
        &exp_ok_earlier,
        ExperimentStatus::Succeeded,
        Some(0),
        6_100,
        6_200,
        "completed_zero_exit",
    )?;
    store.record_metrics(
        &exp_ok_earlier,
        1,
        6_250,
        &[
            ExtractedMetric::from_f64("loss", Some(1), None, 0.45, None, false),
            ExtractedMetric::from_f64("loss", Some(2), None, 0.321, None, false),
        ],
    )?;
    let exp_fail_after_ok = create("exp_parity_after_ok_fail", "after_ok", 7_000)?;
    finish(
        &exp_fail_after_ok,
        ExperimentStatus::Failed,
        Some(2),
        7_100,
        7_200,
        "non_zero_exit:2",
    )?;
    Ok(())
}

#[test]
fn phase_a_repro_brief_sqlite_and_in_memory_parity_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("repro_brief_parity")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let sqlite_store = SqliteExperimentStore::open(&db_path)?;
    let memory_store = InMemoryStore::new();
    let workspace_id = WorkspaceId::new("default")?;
    seed_parity_brief_store(&sqlite_store, &workspace_id)?;
    seed_parity_brief_store(&memory_store, &workspace_id)?;
    let sqlite_brief = siftrun_worker::build_repro_brief(&sqlite_store, &workspace_id)?;
    let memory_brief = siftrun_worker::build_repro_brief(&memory_store, &workspace_id)?;
    assert_eq!(sqlite_brief, memory_brief);
    let sqlite_bytes = serde_json::to_vec(&sqlite_brief)?;
    let memory_bytes = serde_json::to_vec(&memory_brief)?;
    assert_eq!(sqlite_bytes, memory_bytes);
    assert!(sqlite_bytes.len() <= siftrun_core::MAX_REPRO_BRIEF_BYTES);
    assert_eq!(
        sqlite_brief.generated_from_schema,
        siftrun_core::SQLITE_SCHEMA_VERSION
    );
    assert_eq!(sqlite_brief.best_runs.len(), 2);
    assert_eq!(sqlite_brief.best_runs[0].name, "after_ok");
    assert_eq!(sqlite_brief.best_runs[1].name, "retry_name");
    assert_eq!(
        sqlite_brief.best_runs[0].target_metric.as_deref(),
        Some("loss")
    );
    let after_ok_loss = sqlite_brief.best_runs[0]
        .best_value
        .ok_or("missing after_ok loss value")?;
    assert!((after_ok_loss - 0.321).abs() <= 1e-12);
    assert_eq!(
        sqlite_brief.best_runs[1].target_metric.as_deref(),
        Some("f1")
    );
    let retry_f1 = sqlite_brief.best_runs[1]
        .best_value
        .ok_or("missing retry f1 value")?;
    assert!((retry_f1 - 0.77).abs() <= 1e-12);
    assert!(
        sqlite_brief
            .latest_artifacts
            .iter()
            .any(|artifact| artifact.path_rel == "checkpoints/model.pt" && artifact.is_checkpoint)
    );
    let failure_names: Vec<&str> = sqlite_brief
        .open_failures
        .iter()
        .map(|failure| failure.name.as_str())
        .collect();
    assert_eq!(failure_names, vec!["after_ok", "boom"]);
    assert_eq!(
        sqlite_brief.open_failures[0].exp_id,
        ExperimentId::new("exp_parity_after_ok_fail")?
    );
    Ok(())
}

fn seed_parity_compare_store<S: ExperimentStore>(
    store: &S,
    workspace_id: &WorkspaceId,
) -> Result<(ExperimentId, ExperimentId, ExperimentId), Box<dyn Error>> {
    store.ensure_workspace(&WorkspaceRecord {
        workspace_id: workspace_id.clone(),
        root_path: ".".to_owned(),
        config_version: siftrun_core::CONFIG_SCHEMA_VERSION,
        created_at_ms: 1,
        updated_at_ms: 1,
    })?;

    struct ParityCompareRunSpec {
        exp_raw: &'static str,
        name: &'static str,
        lr: &'static str,
        ts: i64,
        loss: f64,
        acc: f64,
        zero_m: f64,
        dirty: bool,
    }

    let runs = [
        ParityCompareRunSpec {
            exp_raw: "exp_cmp_par_1",
            name: "baseline",
            lr: "1e-3",
            ts: 1_000,
            loss: 0.40,
            acc: 80.0,
            zero_m: 0.0,
            dirty: false,
        },
        ParityCompareRunSpec {
            exp_raw: "exp_cmp_par_2",
            name: "tuned_lr",
            lr: "3e-4",
            ts: 2_000,
            loss: 0.30,
            acc: 88.0,
            zero_m: 2.5,
            dirty: true,
        },
        ParityCompareRunSpec {
            exp_raw: "exp_cmp_par_3",
            name: "low_lr",
            lr: "1e-4",
            ts: 3_000,
            loss: 0.20,
            acc: 92.0,
            zero_m: 5.0,
            dirty: false,
        },
    ];

    let mut ids = Vec::new();
    for (idx, spec) in runs.iter().enumerate() {
        let exp_raw = spec.exp_raw;
        let name = spec.name;
        let lr = spec.lr;
        let ts = spec.ts;
        let loss = spec.loss;
        let acc = spec.acc;
        let zero_m = spec.zero_m;
        let dirty = spec.dirty;
        let exp_id = ExperimentId::new(exp_raw)?;
        let cmd = vec![
            "python".to_owned(),
            "train.py".to_owned(),
            "--lr".to_owned(),
            lr.to_owned(),
            "--epochs".to_owned(),
            "10".to_owned(),
        ];
        store.create_experiment(&NewExperiment {
            exp_id: exp_id.clone(),
            workspace_id: workspace_id.clone(),
            name: name.to_owned(),
            idempotency_key: None,
            command: cmd,
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 60,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: ts,
        })?;
        store.transition_status(&StatusTransition {
            exp_id: exp_id.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Running,
            reason: "started".to_owned(),
            exit_code: None,
            os_pid: None,
            now_ms: ts + 100,
        })?;
        store.transition_status(&StatusTransition {
            exp_id: exp_id.clone(),
            expected_from: ExperimentStatus::Running,
            to_status: ExperimentStatus::Succeeded,
            reason: "completed_zero_exit".to_owned(),
            exit_code: Some(0),
            os_pid: None,
            now_ms: ts + 200,
        })?;
        let mut metrics = vec![
            ExtractedMetric::from_f64("loss", Some(1), None, loss + 0.25, None, false),
            ExtractedMetric::from_f64("loss", Some(2), None, loss, None, false),
            ExtractedMetric::from_f64("acc", Some(2), None, acc, Some("%".to_owned()), false),
            ExtractedMetric::from_f64("zero_m", Some(2), None, zero_m, None, false),
        ];
        if idx == 1 {
            metrics.push(ExtractedMetric::from_f64(
                "loss",
                Some(3),
                None,
                f64::NAN,
                None,
                true,
            ));
        }
        store.record_metrics(&exp_id, 1, ts + 250, &metrics)?;

        let mut hp = BTreeMap::new();
        hp.insert("lr".to_owned(), lr.to_owned());
        hp.insert("epochs".to_owned(), "10".to_owned());
        if idx == 1 {
            hp.insert("warmup".to_owned(), "50".to_owned());
        }
        store.record_run_lineage(&siftrun_core::RunLineage {
            exp_id: exp_id.clone(),
            git_head: Some("0123456789abcdef0123456789abcdef01234567".to_owned()),
            git_dirty: dirty,
            dirty_diff_sha256: if dirty {
                Some(siftrun_core::sha256_hex(b"dirty-patch"))
            } else {
                None
            },
            diff_truncated: false,
            command_fingerprint: siftrun_core::sha256_hex(format!("cmd-{exp_raw}").as_bytes()),
            env_fingerprint: siftrun_core::sha256_hex(b"env-common"),
            hyperparams: hp,
            created_at_ms: ts,
        })?;
        store.record_run_artifacts(
            &exp_id,
            &[
                ArtifactEntry {
                    path_rel: format!("checkpoints/{name}.pt"),
                    change_kind: ArtifactChangeKind::Created,
                    size_bytes: 1_024 + (idx as u64) * 512,
                    sha256: None,
                    mtime_ms: Some(ts + 200),
                    is_text: false,
                    text_excerpt: None,
                },
                ArtifactEntry {
                    path_rel: format!("reports/{name}.json"),
                    change_kind: ArtifactChangeKind::Created,
                    size_bytes: 256,
                    sha256: None,
                    mtime_ms: Some(ts + 200),
                    is_text: true,
                    text_excerpt: Some("ok".to_owned()),
                },
            ],
            ts + 200,
        )?;
        ids.push(exp_id);
    }
    Ok((ids[0].clone(), ids[1].clone(), ids[2].clone()))
}

#[test]
fn phase_b_compare_multi_run_sqlite_and_in_memory_parity_lock() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("compare_parity_lock")?;
    let wandb_dir = ws.path().join("ext_wandb").join("files");
    std::fs::create_dir_all(&wandb_dir)?;
    std::fs::write(
        wandb_dir.join("wandb-summary.json"),
        r#"{"_step": 10, "val/loss": 0.22}"#,
    )?;
    std::fs::write(
        wandb_dir.join("config.yaml"),
        "lr:\n  desc: null\n  value: 0.0002\n",
    )?;

    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let sqlite_store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let memory_store = Arc::new(InMemoryStore::new());
    let workspace_id = WorkspaceId::new("default")?;

    let (exp_1, exp_2, exp_3) = seed_parity_compare_store(sqlite_store.as_ref(), &workspace_id)?;
    let (mem_1, mem_2, mem_3) = seed_parity_compare_store(memory_store.as_ref(), &workspace_id)?;
    assert_eq!((&exp_1, &exp_2, &exp_3), (&mem_1, &mem_2, &mem_3));

    let reader: Arc<dyn siftrun_core::ExternalRunReader> =
        Arc::new(siftrun_log::DefaultExternalRunReader);
    let sqlite_worker = make_worker(
        ws.path(),
        Arc::clone(&sqlite_store) as Arc<dyn ExperimentStore>,
    )?
    .with_external_run_reader(Arc::clone(&reader));
    let memory_worker = make_worker(
        ws.path(),
        Arc::clone(&memory_store) as Arc<dyn ExperimentStore>,
    )?
    .with_external_run_reader(reader);

    let input = LogAndMetricsInput {
        exp_id: exp_1.clone(),
        mode: LogQueryMode::Compare,
        query: None,
        stream: None,
        metric_names: None,
        cursor: None,
        limit: None,
        compare_exp_ids: Some(vec![exp_2.clone(), exp_3.clone()]),
        external_runs: Some(vec!["ext_wandb".to_owned()]),
    };

    let sqlite_json =
        sqlite_worker.query_log_and_metrics_json(RequestId::new("req_cmp_parity")?, input.clone());
    let memory_json =
        memory_worker.query_log_and_metrics_json(RequestId::new("req_cmp_parity")?, input);

    assert!(sqlite_json.len() <= MAX_ENVELOPE_BYTES);
    assert_eq!(sqlite_json.as_str(), memory_json.as_str());

    let sqlite_env: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(sqlite_json.as_str())?;
    let memory_env: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(memory_json.as_str())?;
    assert_eq!(sqlite_env, memory_env);
    assert_eq!(sqlite_env.status, EnvelopeStatus::Ok);
    let cmp = sqlite_env
        .data
        .and_then(|d| d.compare)
        .ok_or("missing compare payload")?;
    cmp.validate()?;
    assert_eq!(cmp.baseline_exp_id, exp_1);
    assert_eq!(cmp.compared_exp_ids, vec![exp_1, exp_2, exp_3]);
    assert_eq!(cmp.rows.len(), 3);
    assert_eq!(cmp.lineage.len(), 3);
    assert_eq!(cmp.artifact_summary.len(), 3);
    assert_eq!(cmp.external_runs.len(), 1);
    assert_eq!(cmp.external_runs[0].format, "wandb_offline");
    assert_eq!(cmp.hyperparam_diff.len(), 2);

    let sqlite_brief = siftrun_worker::build_repro_brief(sqlite_store.as_ref(), &workspace_id)?;
    let memory_brief = siftrun_worker::build_repro_brief(memory_store.as_ref(), &workspace_id)?;
    assert_eq!(sqlite_brief, memory_brief);
    assert_eq!(
        sqlite_brief.best_runs[0].git_head.as_deref(),
        Some("0123456789ab")
    );
    Ok(())
}

#[test]
fn phase_b_experiment_guard_sqlite_and_in_memory_parity_lock() -> Result<(), Box<dyn Error>> {
    use siftrun_core::{EarlyStopGuard, ErrorCode, GuardGoal};

    let ws = TempWorkspace::new("guard_store_parity_lock")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let sqlite_store = SqliteExperimentStore::open(&db_path)?;
    let memory_store = InMemoryStore::new();
    let workspace_id = WorkspaceId::new("default")?;

    let ws_rec = WorkspaceRecord {
        workspace_id: workspace_id.clone(),
        root_path: ws.path().to_string_lossy().into_owned(),
        config_version: siftrun_core::CONFIG_SCHEMA_VERSION,
        created_at_ms: 1_700_010_000_000,
        updated_at_ms: 1_700_010_000_000,
    };
    sqlite_store.ensure_workspace(&ws_rec)?;
    memory_store.ensure_workspace(&ws_rec)?;

    let exp_id = ExperimentId::new("exp_guard_parity_01")?;
    let new_exp = NewExperiment {
        exp_id: exp_id.clone(),
        workspace_id,
        name: "guard_parity_run".to_owned(),
        idempotency_key: None,
        command: vec!["python".to_owned(), "train.py".to_owned()],
        cwd_rel: ".".to_owned(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 60,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms: 1_700_010_000_100,
    };
    sqlite_store.create_experiment(&new_exp)?;
    memory_store.create_experiment(&new_exp)?;

    assert_eq!(sqlite_store.get_experiment_guard(&exp_id)?, None);
    assert_eq!(memory_store.get_experiment_guard(&exp_id)?, None);

    let min_guard = EarlyStopGuard {
        target_metric: "total_loss".to_owned(),
        goal: GuardGoal::Min,
        threshold: 0.25,
        patience_steps: 10,
        plateau_epsilon: 1e-4,
        nan_patience: 5,
        min_warmup_steps: None,
    };
    sqlite_store.set_experiment_guard(&exp_id, Some(&min_guard))?;
    memory_store.set_experiment_guard(&exp_id, Some(&min_guard))?;
    assert_eq!(
        sqlite_store.get_experiment_guard(&exp_id)?,
        Some(min_guard.clone())
    );
    assert_eq!(
        memory_store.get_experiment_guard(&exp_id)?,
        Some(min_guard.clone())
    );

    let max_guard = EarlyStopGuard {
        target_metric: "val_acc".to_owned(),
        goal: GuardGoal::Max,
        threshold: 0.91,
        patience_steps: 8,
        plateau_epsilon: 1e-3,
        nan_patience: 3,
        min_warmup_steps: None,
    };
    sqlite_store.set_experiment_guard(&exp_id, Some(&max_guard))?;
    memory_store.set_experiment_guard(&exp_id, Some(&max_guard))?;
    assert_eq!(
        sqlite_store.get_experiment_guard(&exp_id)?,
        Some(max_guard.clone())
    );
    assert_eq!(
        memory_store.get_experiment_guard(&exp_id)?,
        Some(max_guard.clone())
    );

    let invalid_guards = [
        EarlyStopGuard {
            threshold: f64::NAN,
            ..min_guard.clone()
        },
        EarlyStopGuard {
            threshold: f64::INFINITY,
            ..min_guard.clone()
        },
        EarlyStopGuard {
            target_metric: "   ".to_owned(),
            ..min_guard.clone()
        },
        EarlyStopGuard {
            target_metric: "loss\n".to_owned(),
            ..min_guard.clone()
        },
        EarlyStopGuard {
            plateau_epsilon: -1e-4,
            ..min_guard.clone()
        },
        EarlyStopGuard {
            patience_steps: 0,
            ..min_guard.clone()
        },
        EarlyStopGuard {
            nan_patience: 0,
            ..min_guard
        },
    ];
    for invalid in &invalid_guards {
        assert_eq!(
            sqlite_store
                .set_experiment_guard(&exp_id, Some(invalid))
                .err()
                .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
        assert_eq!(
            memory_store
                .set_experiment_guard(&exp_id, Some(invalid))
                .err()
                .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
        assert_eq!(
            sqlite_store.get_experiment_guard(&exp_id)?,
            Some(max_guard.clone())
        );
        assert_eq!(
            memory_store.get_experiment_guard(&exp_id)?,
            Some(max_guard.clone())
        );
    }

    let missing_id = ExperimentId::new("exp_guard_missing_99")?;
    assert_eq!(
        sqlite_store
            .get_experiment_guard(&missing_id)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        memory_store
            .get_experiment_guard(&missing_id)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        sqlite_store
            .set_experiment_guard(&missing_id, Some(&max_guard))
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        memory_store
            .set_experiment_guard(&missing_id, Some(&max_guard))
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        sqlite_store
            .set_experiment_guard(&missing_id, None)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        memory_store
            .set_experiment_guard(&missing_id, None)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        sqlite_store
            .set_experiment_guard(&missing_id, Some(&invalid_guards[0]))
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert_eq!(
        memory_store
            .set_experiment_guard(&missing_id, Some(&invalid_guards[0]))
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    sqlite_store.set_experiment_guard(&exp_id, None)?;
    memory_store.set_experiment_guard(&exp_id, None)?;
    assert_eq!(sqlite_store.get_experiment_guard(&exp_id)?, None);
    assert_eq!(memory_store.get_experiment_guard(&exp_id)?, None);
    Ok(())
}

#[test]
fn phase_b_gpu_policy_sqlite_and_in_memory_parity_lock() -> Result<(), Box<dyn Error>> {
    use siftrun_core::{ErrorCode, GpuPolicy};

    let ws = TempWorkspace::new("gpu_policy_parity_lock")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let sqlite_store = SqliteExperimentStore::open(&db_path)?;
    let memory_store = InMemoryStore::new();
    let workspace_id = WorkspaceId::new("default")?;

    let ws_rec = WorkspaceRecord {
        workspace_id: workspace_id.clone(),
        root_path: ".".to_owned(),
        config_version: siftrun_core::CONFIG_SCHEMA_VERSION,
        created_at_ms: 1_000,
        updated_at_ms: 1_000,
    };
    sqlite_store.ensure_workspace(&ws_rec)?;
    memory_store.ensure_workspace(&ws_rec)?;

    let exp_id = ExperimentId::new("exp_gpu_pol_parity_01")?;
    let new_exp = NewExperiment {
        exp_id: exp_id.clone(),
        workspace_id,
        name: "gpu_policy_parity".to_owned(),
        idempotency_key: None,
        command: vec!["python".to_owned(), "train.py".to_owned()],
        cwd_rel: ".".to_owned(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 60,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms: 2_000,
    };
    sqlite_store.create_experiment(&new_exp)?;
    memory_store.create_experiment(&new_exp)?;

    assert_eq!(
        sqlite_store.get_experiment_gpu_policy(&exp_id)?,
        memory_store.get_experiment_gpu_policy(&exp_id)?
    );
    assert_eq!(sqlite_store.get_experiment_gpu_policy(&exp_id)?, None);

    let variants = [
        GpuPolicy::Auto,
        GpuPolicy::None,
        GpuPolicy::Pin { index: 2 },
        GpuPolicy::MinVramMb { mb: 16_384 },
    ];
    for policy in variants {
        sqlite_store.set_experiment_gpu_policy(&exp_id, Some(&policy))?;
        memory_store.set_experiment_gpu_policy(&exp_id, Some(&policy))?;
        let sqlite_got = sqlite_store.get_experiment_gpu_policy(&exp_id)?;
        let memory_got = memory_store.get_experiment_gpu_policy(&exp_id)?;
        assert_eq!(sqlite_got, Some(policy));
        assert_eq!(memory_got, sqlite_got);
    }

    let invalid = GpuPolicy::MinVramMb { mb: 0 };
    assert_eq!(
        sqlite_store
            .set_experiment_gpu_policy(&exp_id, Some(&invalid))
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert_eq!(
        memory_store
            .set_experiment_gpu_policy(&exp_id, Some(&invalid))
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert_eq!(
        sqlite_store.get_experiment_gpu_policy(&exp_id)?,
        Some(GpuPolicy::MinVramMb { mb: 16_384 })
    );
    assert_eq!(
        memory_store.get_experiment_gpu_policy(&exp_id)?,
        Some(GpuPolicy::MinVramMb { mb: 16_384 })
    );

    sqlite_store.set_experiment_gpu_policy(&exp_id, None)?;
    memory_store.set_experiment_gpu_policy(&exp_id, None)?;
    assert_eq!(sqlite_store.get_experiment_gpu_policy(&exp_id)?, None);
    assert_eq!(memory_store.get_experiment_gpu_policy(&exp_id)?, None);

    let missing_id = ExperimentId::new("exp_gpu_pol_missing")?;
    assert_eq!(
        sqlite_store
            .get_experiment_gpu_policy(&missing_id)
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        memory_store
            .get_experiment_gpu_policy(&missing_id)
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        sqlite_store
            .set_experiment_gpu_policy(&missing_id, Some(&GpuPolicy::Auto))
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        memory_store
            .set_experiment_gpu_policy(&missing_id, Some(&GpuPolicy::Auto))
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        sqlite_store
            .set_experiment_gpu_policy(&missing_id, None)
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        memory_store
            .set_experiment_gpu_policy(&missing_id, None)
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::NotFound)
    );
    assert_eq!(
        sqlite_store
            .set_experiment_gpu_policy(&missing_id, Some(&invalid))
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert_eq!(
        memory_store
            .set_experiment_gpu_policy(&missing_id, Some(&invalid))
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );
    Ok(())
}
