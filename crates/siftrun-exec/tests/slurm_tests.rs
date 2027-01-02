use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::future::Future;
use std::path::PathBuf;
use std::pin::{Pin, pin};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use siftrun_core::{
    CancelToken, CommandExecutor, CoreError, ErrorCode, ExecRequest, ExecTargetKind,
    ExecTargetSpec, ExecTermination, ExperimentId, LogStream, LogStreamSink, SlurmProfileConfig,
    SshProfileConfig,
};
use siftrun_exec::{
    RemoteCmdOutput, SlurmCommandRunner, SlurmExecutor, SlurmSacctResult, build_sbatch_command,
    build_sbatch_script, map_slurm_state_to_outcome, parse_sacct_result, parse_sbatch_job_id,
};
use tokio::sync::Notify;

#[derive(Default)]
struct RecordingSink {
    stdout: Mutex<Vec<u8>>,
    stderr: Mutex<Vec<u8>>,
    stdout_notify: Notify,
}

impl RecordingSink {
    fn stdout_string(&self) -> String {
        let guard = match self.stdout.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        String::from_utf8_lossy(&guard).into_owned()
    }

    fn stderr_string(&self) -> String {
        let guard = match self.stderr.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        String::from_utf8_lossy(&guard).into_owned()
    }

    async fn wait_for_stdout_substring(&self, needle: &str, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let mut notified = pin!(self.stdout_notify.notified());
            notified.as_mut().enable();
            if self.stdout_string().contains(needle) {
                return true;
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            if tokio::time::timeout(remaining, notified).await.is_err() {
                return self.stdout_string().contains(needle);
            }
        }
    }
}

impl LogStreamSink for RecordingSink {
    fn on_chunk(&self, stream: LogStream, bytes: &[u8]) {
        let target = match stream {
            LogStream::Stdout => &self.stdout,
            LogStream::Stderr => &self.stderr,
        };
        let mut guard = match target.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.extend_from_slice(bytes);
        drop(guard);
        if stream == LogStream::Stdout {
            self.stdout_notify.notify_waiters();
        }
    }
}

fn build_test_runtime() -> Result<tokio::runtime::Runtime, Box<dyn Error>> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    Ok(rt)
}

fn sample_slurm_profile() -> SlurmProfileConfig {
    SlurmProfileConfig {
        ssh: SshProfileConfig {
            host: "login.hpc.edu".to_owned(),
            port: 22,
            user: "researcher".to_owned(),
            key_path: PathBuf::from("/keys/id_ed25519"),
            known_hosts_path: PathBuf::from("/keys/known_hosts"),
            remote_workdir: "/scratch/lab".to_owned(),
        },
        partition: Some("gpu".to_owned()),
        qos: Some("high".to_owned()),
        account: Some("ai_lab".to_owned()),
        default_time_limit_mins: Some(60),
        extra_sbatch_args: vec!["--mem=32G".to_owned(), "--cpus-per-task=8".to_owned()],
    }
}

struct PollStep {
    squeue_stdout: String,
    append_log: String,
    append_err: String,
}

struct MockSlurmState {
    sbatch_stdout: String,
    poll_steps: VecDeque<PollStep>,
    repeat_last_squeue: Option<String>,
    sacct_stdout: String,
    on_scancel_append_log: String,
    remote_log: Vec<u8>,
    remote_err: Vec<u8>,
    commands: Vec<String>,
    tail_log_offsets: Vec<u64>,
    scancel_calls: Vec<(String, bool)>,
    jobid_commands: Vec<String>,
    script_write_commands: Vec<String>,
}

impl MockSlurmState {
    fn new(sbatch_stdout: &str, sacct_stdout: &str) -> Self {
        Self {
            sbatch_stdout: sbatch_stdout.to_owned(),
            poll_steps: VecDeque::new(),
            repeat_last_squeue: None,
            sacct_stdout: sacct_stdout.to_owned(),
            on_scancel_append_log: String::new(),
            remote_log: Vec::new(),
            remote_err: Vec::new(),
            commands: Vec::new(),
            tail_log_offsets: Vec::new(),
            scancel_calls: Vec::new(),
            jobid_commands: Vec::new(),
            script_write_commands: Vec::new(),
        }
    }
}

struct MockSlurmRunner {
    state: Mutex<MockSlurmState>,
}

impl MockSlurmRunner {
    fn new(state: MockSlurmState) -> Self {
        Self {
            state: Mutex::new(state),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, MockSlurmState> {
        match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

fn parse_tail_offset_and_limit(cmd: &str) -> Option<(u64, usize)> {
    let after_plus = cmd.strip_prefix("tail -c +")?;
    let (offset_str, rest) = after_plus.split_once(' ')?;
    let one_based = offset_str.parse::<u64>().ok()?;
    let (_, head_rest) = rest.split_once("| head -c ")?;
    let max_bytes = head_rest.trim().parse::<usize>().ok()?;
    Some((one_based, max_bytes))
}

impl SlurmCommandRunner for MockSlurmRunner {
    fn run_remote<'a>(
        &'a self,
        _profile: &'a SlurmProfileConfig,
        command: &'a str,
        _timeout: Duration,
        cancel: &'a CancelToken,
    ) -> Pin<Box<dyn Future<Output = Result<RemoteCmdOutput, CoreError>> + Send + 'a>> {
        let cmd = command.to_owned();
        let was_cancelled = cancel.is_cancelled();
        Box::pin(async move {
            let mut st = self.lock_state();
            st.commands.push(cmd.clone());

            if cmd.starts_with("mkdir -p -- ") {
                st.script_write_commands.push(cmd);
                return Ok(RemoteCmdOutput::from_raw_bytes(
                    0,
                    Vec::new(),
                    Vec::new(),
                    false,
                    false,
                ));
            }

            if cmd.starts_with("sbatch ") {
                return Ok(RemoteCmdOutput::from_raw_bytes(
                    0,
                    st.sbatch_stdout.as_bytes().to_vec(),
                    Vec::new(),
                    false,
                    false,
                ));
            }

            if cmd.contains(".jobid") {
                st.jobid_commands.push(cmd);
                return Ok(RemoteCmdOutput::from_raw_bytes(
                    0,
                    Vec::new(),
                    Vec::new(),
                    false,
                    false,
                ));
            }

            if cmd.starts_with("squeue ") {
                if let Some(step) = st.poll_steps.pop_front() {
                    st.remote_log.extend_from_slice(step.append_log.as_bytes());
                    st.remote_err.extend_from_slice(step.append_err.as_bytes());
                    return Ok(RemoteCmdOutput::from_raw_bytes(
                        0,
                        step.squeue_stdout.into_bytes(),
                        Vec::new(),
                        false,
                        false,
                    ));
                }
                let fallback = st.repeat_last_squeue.clone().unwrap_or_default();
                return Ok(RemoteCmdOutput::from_raw_bytes(
                    0,
                    fallback.into_bytes(),
                    Vec::new(),
                    false,
                    false,
                ));
            }

            if cmd.starts_with("tail -c +") {
                let (one_based, max_bytes) =
                    parse_tail_offset_and_limit(&cmd).ok_or_else(|| {
                        CoreError::ExecutionFailure(format!("malformed tail command: {cmd}"))
                    })?;
                let start_idx = usize::try_from(one_based.saturating_sub(1)).unwrap_or(usize::MAX);
                let is_err_log = cmd.contains(".err'");
                if !is_err_log {
                    st.tail_log_offsets.push(one_based);
                }
                let source = if is_err_log {
                    &st.remote_err
                } else {
                    &st.remote_log
                };
                let slice = if start_idx >= source.len() {
                    &[][..]
                } else {
                    let end = source.len().min(start_idx.saturating_add(max_bytes));
                    &source[start_idx..end]
                };
                return Ok(RemoteCmdOutput::from_raw_bytes(
                    0,
                    slice.to_vec(),
                    Vec::new(),
                    false,
                    false,
                ));
            }

            if cmd.starts_with("sacct ") {
                return Ok(RemoteCmdOutput::from_raw_bytes(
                    0,
                    st.sacct_stdout.as_bytes().to_vec(),
                    Vec::new(),
                    false,
                    false,
                ));
            }

            if cmd.starts_with("scancel ") {
                st.scancel_calls.push((cmd, was_cancelled));
                let extra = st.on_scancel_append_log.clone();
                if !extra.is_empty() {
                    st.remote_log.extend_from_slice(extra.as_bytes());
                }
                return Ok(RemoteCmdOutput::from_raw_bytes(
                    0,
                    Vec::new(),
                    Vec::new(),
                    false,
                    false,
                ));
            }

            Err(CoreError::ExecutionFailure(format!(
                "unexpected mock slurm command: {cmd}"
            )))
        })
    }
}

#[test]
fn slurm_script_and_sbatch_command_quoting_and_validation() -> Result<(), Box<dyn Error>> {
    let mut env = BTreeMap::new();
    env.insert(
        "MSG".to_owned(),
        "a'b\"c $(id) `whoami` ; rm -rf /\nEOF\nline3".to_owned(),
    );
    let argv = vec![
        "python3".to_owned(),
        "train.py".to_owned(),
        "--tag".to_owned(),
        "exp's $(bad)".to_owned(),
    ];
    let script = build_sbatch_script("/scratch/lab", "sub/run", &env, &argv)?;
    assert!(script.starts_with("#!/usr/bin/env bash\nset -euo pipefail\n"));
    assert!(script.contains("cd -- '/scratch/lab/sub/run'"));
    assert!(script.contains("export MSG='a'\\''b\"c $(id) `whoami` ; rm -rf /\nEOF\nline3'"));
    assert!(script.contains("&& exec -- 'python3' 'train.py' '--tag' 'exp'\\''s $(bad)'\n"));

    let mut bad_env = BTreeMap::new();
    bad_env.insert("BAD-KEY".to_owned(), "1".to_owned());
    assert_eq!(
        build_sbatch_script("/scratch/lab", ".", &bad_env, &argv)
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert_eq!(
        build_sbatch_script("/scratch/lab", "../escape", &BTreeMap::new(), &argv)
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::PathTraversalDenied)
    );

    let profile = sample_slurm_profile();
    let default_time_cmd = build_sbatch_command(
        &profile,
        None,
        None,
        "exp_time_default",
        ".siftrun/slurm/exp_time_default.sh",
        ".siftrun/slurm/exp_time_default.log",
        ".siftrun/slurm/exp_time_default.err",
    )?;
    assert!(default_time_cmd.contains("'--time=60'"));
    assert!(!default_time_cmd.contains("--gres=gpu:"));

    let explicit_cmd = build_sbatch_command(
        &profile,
        Some(4),
        Some(180),
        "exp_gpu_4",
        ".siftrun/slurm/exp_gpu_4.sh",
        ".siftrun/slurm/exp_gpu_4.log",
        ".siftrun/slurm/exp_gpu_4.err",
    )?;
    assert!(explicit_cmd.contains("'--gres=gpu:4'"));
    assert!(explicit_cmd.contains("'--time=180'"));

    let mut evil_profile = profile;
    evil_profile.extra_sbatch_args = vec!["--uid=0".to_owned()];
    assert_eq!(
        build_sbatch_command(
            &evil_profile,
            Some(1),
            Some(30),
            "exp_evil",
            ".siftrun/slurm/exp_evil.sh",
            ".siftrun/slurm/exp_evil.log",
            ".siftrun/slurm/exp_evil.err",
        )
        .err()
        .map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );

    Ok(())
}

#[test]
fn slurm_parse_sbatch_job_id_sacct_primary_row_and_state_mapping() -> Result<(), Box<dyn Error>> {
    assert_eq!(parse_sbatch_job_id("12345")?, "12345");
    assert_eq!(parse_sbatch_job_id("12345;cluster_a\n")?, "12345");
    for bad in ["0", "abc", "", "  ", "123;c\n456"] {
        assert_eq!(
            parse_sbatch_job_id(bad).err().map(|e| e.code()),
            Some(ErrorCode::ExecutionFailure),
            "bad={bad:?}"
        );
    }

    let sacct_output = concat!(
        "12345.batch|FAILED|1:0\n",
        "12345.extern|COMPLETED|0:0\n",
        "123450|FAILED|9:0\n",
        "12345|COMPLETED|0:0\n"
    );
    assert_eq!(
        parse_sacct_result(sacct_output, "12345"),
        Some(SlurmSacctResult {
            job_id: "12345".to_owned(),
            state: "COMPLETED".to_owned(),
            exit_code: Some(0),
            signal: None,
        })
    );

    assert_eq!(
        map_slurm_state_to_outcome("COMPLETED", Some(0)),
        (ExecTermination::Completed, Some(0))
    );
    assert_eq!(
        map_slurm_state_to_outcome("FAILED", Some(5)),
        (ExecTermination::Completed, Some(5))
    );
    assert_eq!(
        map_slurm_state_to_outcome("OUT_OF_MEMORY", Some(0)),
        (ExecTermination::Completed, Some(137))
    );
    assert_eq!(
        map_slurm_state_to_outcome("TIMEOUT", None),
        (ExecTermination::TimedOut, None)
    );
    assert_eq!(
        map_slurm_state_to_outcome("CANCELLED by 1000", Some(0)),
        (ExecTermination::Cancelled, None)
    );
    Ok(())
}

#[test]
fn slurm_full_lifecycle_pending_running_completed_streams_incremental_offsets_zero_loss()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let mut state = MockSlurmState::new(
        "54321;hpc_cluster\n",
        "54321.batch|COMPLETED|0:0\n54321.extern|COMPLETED|0:0\n54321|COMPLETED|0:0\n",
    );
    state.poll_steps.push_back(PollStep {
        squeue_stdout: "PENDING\n".to_owned(),
        append_log: String::new(),
        append_err: String::new(),
    });
    state.poll_steps.push_back(PollStep {
        squeue_stdout: "RUNNING\n".to_owned(),
        append_log: "epoch=1 loss=0.9\n".to_owned(),
        append_err: "warn1\n".to_owned(),
    });
    state.poll_steps.push_back(PollStep {
        squeue_stdout: "RUNNING\n".to_owned(),
        append_log: "epoch=2 loss=0.5\n".to_owned(),
        append_err: "warn2\n".to_owned(),
    });
    state.poll_steps.push_back(PollStep {
        squeue_stdout: String::new(),
        append_log: "epoch=3 loss=0.2\n".to_owned(),
        append_err: String::new(),
    });

    let runner = Arc::new(MockSlurmRunner::new(state));
    let mut profiles = BTreeMap::new();
    profiles.insert("h100".to_owned(), sample_slurm_profile());

    let executor = SlurmExecutor::new(profiles, Arc::clone(&runner))
        .with_poll_intervals(Duration::from_millis(5), Duration::from_millis(10));
    assert_eq!(executor.target_kind(), ExecTargetKind::Slurm);
    assert!(executor.profile("h100").is_some());

    let request = ExecRequest {
        exp_id: ExperimentId::new("exp_slurm_lifecycle")?,
        workspace_root: PathBuf::from("."),
        cwd_rel: "runs/a".to_owned(),
        command: vec!["python3".to_owned(), "train.py".to_owned()],
        env: BTreeMap::from([("SEED".to_owned(), "7".to_owned())]),
        target: ExecTargetSpec::Slurm {
            profile: "h100".to_owned(),
            gpus: Some(2),
            time_limit_mins: Some(90),
        },
        timeout_secs: 30,
    };

    rt.block_on(async {
        let sink = Arc::new(RecordingSink::default());
        let outcome = executor
            .execute(&request, CancelToken::new(), sink.clone())
            .await?;

        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(0));
        assert_eq!(outcome.os_pid, None);
        assert_eq!(
            sink.stdout_string(),
            "epoch=1 loss=0.9\nepoch=2 loss=0.5\nepoch=3 loss=0.2\n"
        );
        assert_eq!(sink.stderr_string(), "warn1\nwarn2\n");

        let st = runner.lock_state();
        assert_eq!(st.script_write_commands.len(), 1);
        assert!(st.script_write_commands[0].contains("printf '%s'"));
        assert!(!st.script_write_commands[0].contains("<<"));
        assert_eq!(st.jobid_commands.len(), 1);
        assert!(st.jobid_commands[0].contains("'54321'"));
        assert!(st.jobid_commands[0].contains("exp_slurm_lifecycle.jobid"));
        assert!(st.scancel_calls.is_empty());
        assert_eq!(st.tail_log_offsets, vec![1, 1, 18, 35, 52]);
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn slurm_multi_chunk_burst_streams_exact_bytes_without_duplication() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let payload = "0123456789abcdef_GHIJKLMNOPQRSTUV_wxyz0123456789_END!\n";
    let mut state = MockSlurmState::new("60001\n", "60001|COMPLETED|0:0\n");
    state.poll_steps.push_back(PollStep {
        squeue_stdout: String::new(),
        append_log: payload.to_owned(),
        append_err: String::new(),
    });

    let runner = Arc::new(MockSlurmRunner::new(state));
    let mut profiles = BTreeMap::new();
    profiles.insert("h100".to_owned(), sample_slurm_profile());

    let executor = SlurmExecutor::new(profiles, Arc::clone(&runner))
        .with_poll_intervals(Duration::from_millis(5), Duration::from_millis(10))
        .with_log_chunk_bytes(16);

    let request = ExecRequest {
        exp_id: ExperimentId::new("exp_slurm_burst")?,
        workspace_root: PathBuf::from("."),
        cwd_rel: ".".to_owned(),
        command: vec!["python3".to_owned(), "burst.py".to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Slurm {
            profile: "h100".to_owned(),
            gpus: None,
            time_limit_mins: None,
        },
        timeout_secs: 30,
    };

    rt.block_on(async {
        let sink = Arc::new(RecordingSink::default());
        let outcome = executor
            .execute(&request, CancelToken::new(), sink.clone())
            .await?;
        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(0));
        assert_eq!(sink.stdout_string(), payload);

        let st = runner.lock_state();
        assert_eq!(st.tail_log_offsets, vec![1, 17, 33, 49, 55]);
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn slurm_sacct_terminal_outcomes_and_empty_sacct_fallback() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let cases = [
        (
            "COMPLETED\n",
            "70001|COMPLETED|0:0\n",
            ExecTermination::Completed,
            Some(0),
        ),
        (
            "FAILED\n",
            "70001|FAILED|3:0\n",
            ExecTermination::Completed,
            Some(3),
        ),
        (
            "OUT_OF_MEMORY\n",
            "70001|OUT_OF_MEMORY|0:9\n",
            ExecTermination::Completed,
            Some(137),
        ),
        (
            "TIMEOUT\n",
            "70001|TIMEOUT|0:0\n",
            ExecTermination::TimedOut,
            None,
        ),
        (
            "CANCELLED+\n",
            "70001|CANCELLED by 1000|0:15\n",
            ExecTermination::Cancelled,
            None,
        ),
        ("COMPLETED\n", "", ExecTermination::Completed, Some(0)),
        ("FAILED\n", "", ExecTermination::Completed, Some(1)),
        ("", "", ExecTermination::Completed, Some(0)),
    ];

    rt.block_on(async {
        for (idx, (squeue_line, sacct_line, expected_term, expected_code)) in
            cases.into_iter().enumerate()
        {
            let mut state = MockSlurmState::new("70001\n", sacct_line);
            state.poll_steps.push_back(PollStep {
                squeue_stdout: squeue_line.to_owned(),
                append_log: String::new(),
                append_err: String::new(),
            });
            let runner = Arc::new(MockSlurmRunner::new(state));
            let mut profiles = BTreeMap::new();
            profiles.insert("h100".to_owned(), sample_slurm_profile());
            let executor = SlurmExecutor::new(profiles, runner)
                .with_poll_intervals(Duration::from_millis(5), Duration::from_millis(10));
            let req = ExecRequest {
                exp_id: ExperimentId::new(format!("exp_case_{idx}"))?,
                workspace_root: PathBuf::from("."),
                cwd_rel: ".".to_owned(),
                command: vec!["python3".to_owned(), "train.py".to_owned()],
                env: BTreeMap::new(),
                target: ExecTargetSpec::Slurm {
                    profile: "h100".to_owned(),
                    gpus: Some(1),
                    time_limit_mins: Some(15),
                },
                timeout_secs: 30,
            };
            let sink = Arc::new(RecordingSink::default());
            let outcome = executor.execute(&req, CancelToken::new(), sink).await?;
            assert_eq!(outcome.termination, expected_term, "case {idx}");
            assert_eq!(outcome.exit_code, expected_code, "case {idx}");
        }
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn slurm_live_cancellation_triggers_scancel_and_final_log_drain() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let mut state = MockSlurmState::new("77777\n", "");
    state.poll_steps.push_back(PollStep {
        squeue_stdout: "RUNNING\n".to_owned(),
        append_log: "before-cancel\n".to_owned(),
        append_err: String::new(),
    });
    state.repeat_last_squeue = Some("RUNNING\n".to_owned());
    state.on_scancel_append_log = "after-scancel-flush\n".to_owned();

    let runner = Arc::new(MockSlurmRunner::new(state));
    let mut profiles = BTreeMap::new();
    profiles.insert("h100".to_owned(), sample_slurm_profile());
    let executor = SlurmExecutor::new(profiles, Arc::clone(&runner))
        .with_poll_intervals(Duration::from_millis(15), Duration::from_millis(30));

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_slurm_cancel")?,
        workspace_root: PathBuf::from("."),
        cwd_rel: ".".to_owned(),
        command: vec!["python3".to_owned(), "train.py".to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Slurm {
            profile: "h100".to_owned(),
            gpus: Some(1),
            time_limit_mins: Some(60),
        },
        timeout_secs: 30,
    };

    rt.block_on(async {
        let cancel = CancelToken::new();
        let trigger = cancel.clone();
        let sink = Arc::new(RecordingSink::default());
        let wait_sink = Arc::clone(&sink);
        let cancel_task = tokio::spawn(async move {
            let ready = wait_sink
                .wait_for_stdout_substring("before-cancel", Duration::from_secs(5))
                .await;
            assert!(ready, "expected initial slurm log chunk before cancel");
            trigger.cancel();
        });

        let start = Instant::now();
        let outcome = executor.execute(&req, cancel, sink.clone()).await?;
        cancel_task.await?;

        assert_eq!(outcome.termination, ExecTermination::Cancelled);
        assert_eq!(outcome.exit_code, None);
        assert!(start.elapsed() < Duration::from_secs(5));
        assert_eq!(sink.stdout_string(), "before-cancel\nafter-scancel-flush\n");

        let st = runner.lock_state();
        assert_eq!(st.scancel_calls, vec![("scancel 77777".to_owned(), false)]);
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn slurm_live_timeout_triggers_scancel_and_final_log_drain() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let mut state = MockSlurmState::new("88888\n", "");
    state.poll_steps.push_back(PollStep {
        squeue_stdout: "RUNNING\n".to_owned(),
        append_log: "running-step\n".to_owned(),
        append_err: String::new(),
    });
    state.repeat_last_squeue = Some("RUNNING\n".to_owned());
    state.on_scancel_append_log = "timeout-tail\n".to_owned();

    let runner = Arc::new(MockSlurmRunner::new(state));
    let mut profiles = BTreeMap::new();
    profiles.insert("h100".to_owned(), sample_slurm_profile());
    let executor = SlurmExecutor::new(profiles, Arc::clone(&runner))
        .with_poll_intervals(Duration::from_millis(20), Duration::from_millis(40));

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_slurm_timeout")?,
        workspace_root: PathBuf::from("."),
        cwd_rel: ".".to_owned(),
        command: vec!["python3".to_owned(), "train.py".to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Slurm {
            profile: "h100".to_owned(),
            gpus: Some(1),
            time_limit_mins: Some(60),
        },
        timeout_secs: 1,
    };

    rt.block_on(async {
        let sink = Arc::new(RecordingSink::default());
        let start = Instant::now();
        let outcome = executor
            .execute(&req, CancelToken::new(), sink.clone())
            .await?;

        assert_eq!(outcome.termination, ExecTermination::TimedOut);
        assert_eq!(outcome.exit_code, None);
        assert!(start.elapsed() < Duration::from_secs(5));
        assert_eq!(sink.stdout_string(), "running-step\ntimeout-tail\n");

        let st = runner.lock_state();
        assert_eq!(st.scancel_calls, vec![("scancel 88888".to_owned(), false)]);
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn slurm_rejects_unknown_profile_wrong_target_and_handles_pre_cancelled()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let runner = Arc::new(MockSlurmRunner::new(MockSlurmState::new("99999\n", "")));
    let mut profiles = BTreeMap::new();
    profiles.insert("h100".to_owned(), sample_slurm_profile());
    let executor = SlurmExecutor::new(profiles, Arc::clone(&runner));

    rt.block_on(async {
        let sink = Arc::new(RecordingSink::default());

        let unknown_req = ExecRequest {
            exp_id: ExperimentId::new("exp_unknown")?,
            workspace_root: PathBuf::from("."),
            cwd_rel: ".".to_owned(),
            command: vec!["python3".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Slurm {
                profile: "missing_cluster".to_owned(),
                gpus: None,
                time_limit_mins: None,
            },
            timeout_secs: 30,
        };
        assert_eq!(
            executor
                .execute(&unknown_req, CancelToken::new(), sink.clone())
                .await
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::NotFound)
        );

        let wrong_req = ExecRequest {
            exp_id: ExperimentId::new("exp_wrong")?,
            workspace_root: PathBuf::from("."),
            cwd_rel: ".".to_owned(),
            command: vec!["python3".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 30,
        };
        assert_eq!(
            executor
                .execute(&wrong_req, CancelToken::new(), sink.clone())
                .await
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );

        let cancelled = CancelToken::new();
        cancelled.cancel();
        let pre_cancel_req = ExecRequest {
            exp_id: ExperimentId::new("exp_pre_cancel")?,
            workspace_root: PathBuf::from("."),
            cwd_rel: ".".to_owned(),
            command: vec!["python3".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Slurm {
                profile: "h100".to_owned(),
                gpus: None,
                time_limit_mins: None,
            },
            timeout_secs: 30,
        };
        let out = executor.execute(&pre_cancel_req, cancelled, sink).await?;
        assert_eq!(out.termination, ExecTermination::Cancelled);
        assert_eq!(out.exit_code, None);
        assert!(runner.lock_state().commands.is_empty());

        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn slurm_streaming_splits_multibyte_utf8_at_chunk_boundary_without_offset_overshoot()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let payload = "AAA\u{00e9}XYZ\n";
    assert_eq!(payload.len(), 9);
    let mut state = MockSlurmState::new("60002\n", "60002|COMPLETED|0:0\n");
    state.poll_steps.push_back(PollStep {
        squeue_stdout: String::new(),
        append_log: payload.to_owned(),
        append_err: String::new(),
    });

    let runner = Arc::new(MockSlurmRunner::new(state));
    let mut profiles = BTreeMap::new();
    profiles.insert("h100".to_owned(), sample_slurm_profile());

    let executor = SlurmExecutor::new(profiles, Arc::clone(&runner))
        .with_poll_intervals(Duration::from_millis(5), Duration::from_millis(10))
        .with_log_chunk_bytes(4);

    let request = ExecRequest {
        exp_id: ExperimentId::new("exp_slurm_utf8_split")?,
        workspace_root: PathBuf::from("."),
        cwd_rel: ".".to_owned(),
        command: vec!["python3".to_owned(), "utf8.py".to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Slurm {
            profile: "h100".to_owned(),
            gpus: None,
            time_limit_mins: None,
        },
        timeout_secs: 30,
    };

    rt.block_on(async {
        let sink = Arc::new(RecordingSink::default());
        let outcome = executor
            .execute(&request, CancelToken::new(), sink.clone())
            .await?;
        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(0));
        assert_eq!(sink.stdout_string(), payload);

        let st = runner.lock_state();
        assert_eq!(st.tail_log_offsets, vec![1, 5, 9, 10]);
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn slurm_build_sbatch_command_rejects_output_and_error_override_flags() -> Result<(), Box<dyn Error>>
{
    let base = sample_slurm_profile();
    let forbidden_args = [
        "--output",
        "--output=/etc/cron.d/evil",
        "--OUTPUT=/tmp/x",
        "--ou=/tmp/x",
        "--out=/tmp/x",
        "--outp=/tmp/x",
        "--outpu=/tmp/x",
        "--o=/tmp/x",
        "--ou",
        "--out",
        "--error",
        "--error=/tmp/stolen",
        "--ERROR=/tmp/x",
        "--er=/tmp/x",
        "--err=/tmp/x",
        "--erro=/tmp/x",
        "--e=/tmp/x",
        "--er",
        "--err",
        "-o",
        "-o/tmp/x",
        "-o=/tmp/x",
        "-vo",
        "-vo/tmp/x",
        "-kvo/tmp/x",
        "-e",
        "-e/tmp/y",
        "-e=/tmp/y",
        "-ve",
        "-ve/tmp/y",
        "-kve/tmp/y",
    ];
    for bad_arg in forbidden_args {
        let mut profile = base.clone();
        profile.extra_sbatch_args = vec![bad_arg.to_owned()];
        let err = build_sbatch_command(
            &profile,
            Some(1),
            Some(30),
            "exp_override",
            ".siftrun/slurm/exp_override.sh",
            ".siftrun/slurm/exp_override.log",
            ".siftrun/slurm/exp_override.err",
        )
        .err()
        .ok_or_else(|| format!("expected rejection for extra_sbatch_args entry {bad_arg:?}"))?;
        assert_eq!(err.code(), ErrorCode::InvalidInput, "arg={bad_arg:?}");
    }

    let mut allowed = base;
    allowed.extra_sbatch_args = vec![
        "--mem=64G".to_owned(),
        "--open-mode=append".to_owned(),
        "--overcommit".to_owned(),
        "--exclusive".to_owned(),
        "--exclude=node01".to_owned(),
        "--cpus-per-task=4".to_owned(),
    ];
    let cmd = build_sbatch_command(
        &allowed,
        Some(1),
        Some(30),
        "exp_allowed",
        ".siftrun/slurm/exp_allowed.sh",
        ".siftrun/slurm/exp_allowed.log",
        ".siftrun/slurm/exp_allowed.err",
    )?;
    assert!(cmd.contains("'--open-mode=append'"));
    assert!(cmd.contains("'--overcommit'"));
    Ok(())
}

#[test]
fn slurm_parse_sbatch_job_id_validates_cluster_suffix_strictly() -> Result<(), Box<dyn Error>> {
    assert_eq!(parse_sbatch_job_id("12345;gpu-cluster_01.hpc")?, "12345");
    assert_eq!(parse_sbatch_job_id("  987654;cluster_a \r\n")?, "987654");

    for bad in [
        "12345;rm -rf /",
        "12345;cluster;extra",
        "12345;",
        "12345;-bad",
        "12345;a b",
        "12345; cluster",
        "12345 ;cluster",
        "12345;bad$name",
        ";cluster",
        "0;cluster",
    ] {
        let err = parse_sbatch_job_id(bad)
            .err()
            .ok_or_else(|| format!("expected rejection for sbatch output {bad:?}"))?;
        assert_eq!(err.code(), ErrorCode::ExecutionFailure, "raw={bad:?}");
    }
    Ok(())
}

#[test]
fn slurm_executor_duration_max_poll_and_timeouts_do_not_panic() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let mut state = MockSlurmState::new("91919\n", "");
    state.poll_steps.push_back(PollStep {
        squeue_stdout: "RUNNING\n".to_owned(),
        append_log: "max-poll-ready\n".to_owned(),
        append_err: String::new(),
    });
    state.repeat_last_squeue = Some("RUNNING\n".to_owned());

    let runner = Arc::new(MockSlurmRunner::new(state));
    let mut profiles = BTreeMap::new();
    profiles.insert("h100".to_owned(), sample_slurm_profile());

    let executor = SlurmExecutor::new(profiles, Arc::clone(&runner))
        .with_poll_intervals(Duration::MAX, Duration::MAX)
        .with_rpc_timeout(Duration::MAX)
        .with_cancel_timeout(Duration::MAX);

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_slurm_dur_max")?,
        workspace_root: PathBuf::from("."),
        cwd_rel: ".".to_owned(),
        command: vec!["python3".to_owned(), "train.py".to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Slurm {
            profile: "h100".to_owned(),
            gpus: Some(1),
            time_limit_mins: Some(30),
        },
        timeout_secs: 30,
    };

    rt.block_on(async {
        let cancel = CancelToken::new();
        let trigger = cancel.clone();
        let sink = Arc::new(RecordingSink::default());
        let wait_sink = Arc::clone(&sink);
        let cancel_task = tokio::spawn(async move {
            let ready = wait_sink
                .wait_for_stdout_substring("max-poll-ready", Duration::from_secs(5))
                .await;
            assert!(ready, "expected ready line before cancelling");
            trigger.cancel();
        });

        let start = Instant::now();
        let outcome = executor.execute(&req, cancel, sink).await?;
        cancel_task.await?;

        assert_eq!(outcome.termination, ExecTermination::Cancelled);
        assert_eq!(outcome.exit_code, None);
        assert!(start.elapsed() < Duration::from_secs(5));
        assert_eq!(
            runner.lock_state().scancel_calls,
            vec![("scancel 91919".to_owned(), false)]
        );
        Ok::<(), Box<dyn Error>>(())
    })
}
