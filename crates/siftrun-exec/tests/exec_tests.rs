use std::collections::BTreeMap;
use std::error::Error;
#[cfg(windows)]
use std::ffi::OsStr;
use std::future::{Future, poll_fn};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::process::{Command as StdCommand, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::Poll;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use siftrun_core::{
    CancelToken, CommandExecutor, ErrorCode, ExecRequest, ExecTargetKind, ExecTargetSpec,
    ExecTermination, ExperimentId, GpuDevice, GpuProbe, LogStream, LogStreamSink,
    MAX_GPU_PROBE_BYTES, MAX_REASON_LEN,
};
use siftrun_exec::local::format_signal_termination_line;
use siftrun_exec::{
    CommandGpuProbe, LocalExecutor, NO_GPU_SOURCE, NVIDIA_SMI_QUERY_ARGS, NVIDIA_SMI_SOURCE,
    ProbeCommand, ROCM_SMI_QUERY_ARGS, ROCM_SMI_SOURCE, build_remote_exec_command,
    describe_crash_exit_code, posix_shell_quote, resolve_workspace_cwd,
    strip_windows_verbatim_prefix,
};
use tokio::sync::Notify;

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, Box<dyn Error>> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "siftrun_exec_{prefix}_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[derive(Default)]
struct RecordingSink {
    stdout: Mutex<Vec<u8>>,
    stderr: Mutex<Vec<u8>>,
    pids: Mutex<Vec<u32>>,
    stdout_notify: Notify,
}

impl RecordingSink {
    fn stdout_bytes(&self) -> Vec<u8> {
        let guard = match self.stdout.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

    fn stderr_bytes(&self) -> Vec<u8> {
        let guard = match self.stderr.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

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

    fn recorded_pids(&self) -> Vec<u32> {
        let guard = match self.pids.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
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

    fn on_pid(&self, pid: u32) {
        let mut guard = match self.pids.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push(pid);
    }
}

fn build_test_runtime() -> Result<tokio::runtime::Runtime, Box<dyn Error>> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    Ok(rt)
}

fn find_python_binary() -> Option<String> {
    let candidates = if cfg!(windows) {
        ["python", "python3"]
    } else {
        ["python3", "python"]
    };
    for candidate in candidates {
        let ok = StdCommand::new(candidate)
            .arg("--version")
            .output()
            .map(|out| out.status.success())
            .unwrap_or(false);
        if ok {
            return Some(candidate.to_owned());
        }
    }
    None
}

fn build_echo_both_streams_command(
    stdout_payload: &str,
    stderr_payload: &str,
    env_key: &str,
) -> Vec<String> {
    if let Some(python) = find_python_binary() {
        let script = format!(
            "import os,sys; sys.stdout.write(sys.argv[1] + '|' + os.environ.get('{env_key}', '')); sys.stderr.write(sys.argv[2])"
        );
        return vec![
            python,
            "-c".to_owned(),
            script,
            stdout_payload.to_owned(),
            stderr_payload.to_owned(),
        ];
    }

    #[cfg(unix)]
    {
        vec![
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            format!("printf '%s|%s' \"$1\" \"${env_key}\"; printf '%s' \"$2\" >&2"),
            "--".to_owned(),
            stdout_payload.to_owned(),
            stderr_payload.to_owned(),
        ]
    }

    #[cfg(windows)]
    {
        vec![
            "powershell.exe".to_owned(),
            "-NoProfile".to_owned(),
            "-NonInteractive".to_owned(),
            "-Command".to_owned(),
            format!(
                "param($a,$b); [Console]::Out.Write(($a + '|' + [Environment]::GetEnvironmentVariable('{env_key}'))); [Console]::Error.Write($b)"
            ),
            stdout_payload.to_owned(),
            stderr_payload.to_owned(),
        ]
    }
}

fn build_long_running_command() -> Vec<String> {
    #[cfg(unix)]
    {
        vec!["sleep".to_owned(), "30".to_owned()]
    }

    #[cfg(windows)]
    {
        vec![
            "ping".to_owned(),
            "-n".to_owned(),
            "30".to_owned(),
            "127.0.0.1".to_owned(),
        ]
    }
}

#[derive(Default)]
struct PidCleanupGuard {
    pids: Vec<u32>,
}

impl PidCleanupGuard {
    fn track(&mut self, pid: u32) {
        if pid > 0 && !self.pids.contains(&pid) {
            self.pids.push(pid);
        }
    }
}

impl Drop for PidCleanupGuard {
    fn drop(&mut self) {
        for &pid in &self.pids {
            if is_pid_alive(pid) {
                force_kill_pid(pid);
            }
        }
    }
}

fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }

    #[cfg(windows)]
    {
        let filter = format!("PID eq {pid}");
        let Ok(output) = StdCommand::new("tasklist")
            .args(["/FI", &filter, "/NH", "/FO", "CSV"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
        else {
            return false;
        };
        let text = String::from_utf8_lossy(&output.stdout);
        let needle = format!(",\"{pid}\",");
        text.contains(&needle)
    }

    #[cfg(unix)]
    {
        let pid_str = pid.to_string();
        StdCommand::new("kill")
            .args(["-0", &pid_str])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }
}

fn force_kill_pid(pid: u32) {
    if pid == 0 {
        return;
    }

    #[cfg(windows)]
    {
        let pid_str = pid.to_string();
        let _ = StdCommand::new("taskkill")
            .args(["/PID", &pid_str, "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }

    #[cfg(unix)]
    {
        let pid_str = pid.to_string();
        let _ = StdCommand::new("kill")
            .args(["-KILL", &pid_str])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

fn wait_until_pid_dead(pid: u32, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if !is_pid_alive(pid) {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn build_grandchild_spawner_command(pid_file: &Path) -> Vec<String> {
    if let Some(python) = find_python_binary() {
        let script = "import os, pathlib, subprocess, sys, time\ntarget = pathlib.Path(sys.argv[1])\ntmp = target.with_suffix('.tmp')\nchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\ntmp.write_text(f'{os.getpid()},{child.pid}', encoding='utf-8')\ntmp.replace(target)\nsys.stdout.write(f'SPAWNED parent={os.getpid()} grandchild={child.pid}\\n')\nsys.stdout.flush()\ntime.sleep(60)\n";
        return vec![
            python,
            "-c".to_owned(),
            script.to_owned(),
            pid_file.to_string_lossy().into_owned(),
        ];
    }

    #[cfg(unix)]
    {
        vec![
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            "sleep 60 & gpid=$!; tmp=\"$1.tmp\"; printf '%s,%s' \"$$\" \"$gpid\" > \"$tmp\" && mv \"$tmp\" \"$1\"; printf 'SPAWNED parent=%s grandchild=%s\\n' \"$$\" \"$gpid\"; wait".to_owned(),
            "--".to_owned(),
            pid_file.to_string_lossy().into_owned(),
        ]
    }

    #[cfg(windows)]
    {
        vec![
            "powershell.exe".to_owned(),
            "-NoProfile".to_owned(),
            "-NonInteractive".to_owned(),
            "-Command".to_owned(),
            "param($f); $c = Start-Process ping -ArgumentList '-n','60','127.0.0.1' -PassThru -WindowStyle Hidden; $tmp = $f + '.tmp'; [IO.File]::WriteAllText($tmp, \"$PID,$($c.Id)\"); Move-Item -Force $tmp $f; Start-Sleep -Seconds 60".to_owned(),
            pid_file.to_string_lossy().into_owned(),
        ]
    }
}

fn parse_pid_pair(raw: &str) -> Option<(u32, u32)> {
    let mut parts = raw.trim().split(',');
    let parent = parts.next()?.trim().parse::<u32>().ok()?;
    let grandchild = parts.next()?.trim().parse::<u32>().ok()?;
    if parts.next().is_some() || parent == 0 || grandchild == 0 {
        return None;
    }
    Some((parent, grandchild))
}

async fn wait_for_spawned_pids(pid_file: &Path, timeout: Duration) -> Result<(u32, u32), String> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(content) = std::fs::read_to_string(pid_file)
            && let Some(pair) = parse_pid_pair(&content)
        {
            return Ok(pair);
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting for spawned pid file '{}'",
                pid_file.display()
            ));
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

#[test]
fn local_executor_kills_grandchild_process_tree_on_cancel() -> Result<(), Box<dyn Error>> {
    assert!(is_pid_alive(std::process::id()));

    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("tree_cancel")?;
    let pid_file = workspace.path().join("pids_cancel.txt");
    let mut cleanup = PidCleanupGuard::default();

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_tree_cancel")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: build_grandchild_spawner_command(&pid_file),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };

    let executor = LocalExecutor::new();
    let sink = Arc::new(RecordingSink::default());
    let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();
    let cancel = CancelToken::new();
    let trigger = cancel.clone();
    let pid_file_for_task = pid_file.clone();

    let start = Instant::now();
    let (outcome, observed) = rt.block_on(async {
        let cancel_task = tokio::spawn(async move {
            let pair = wait_for_spawned_pids(&pid_file_for_task, Duration::from_secs(10)).await?;
            let grandchild_alive_before = is_pid_alive(pair.1);
            trigger.cancel();
            Ok::<(u32, u32, bool), String>((pair.0, pair.1, grandchild_alive_before))
        });
        let exec_res = executor.execute(&req, cancel, sink_dyn).await;
        let obs_res = cancel_task.await;
        (exec_res, obs_res)
    });
    let wall = start.elapsed();

    let outcome = outcome?;
    let (script_parent_pid, grandchild_pid, grandchild_alive_before) =
        observed.map_err(|err| format!("cancel monitor task join failed: {err}"))??;

    let os_pid = outcome.os_pid.ok_or("expected spawned child os_pid")?;
    cleanup.track(os_pid);
    cleanup.track(script_parent_pid);
    cleanup.track(grandchild_pid);

    assert_eq!(outcome.termination, ExecTermination::Cancelled);
    assert_eq!(outcome.exit_code, None);
    assert!(grandchild_alive_before);
    assert!(wall < Duration::from_secs(12));
    assert!(wait_until_pid_dead(os_pid, Duration::from_secs(3)));
    assert!(wait_until_pid_dead(
        script_parent_pid,
        Duration::from_secs(3)
    ));
    assert!(wait_until_pid_dead(grandchild_pid, Duration::from_secs(3)));
    Ok(())
}

#[test]
fn local_executor_kills_grandchild_process_tree_on_timeout() -> Result<(), Box<dyn Error>> {
    assert!(is_pid_alive(std::process::id()));

    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("tree_timeout")?;
    let pid_file = workspace.path().join("pids_timeout.txt");
    let mut cleanup = PidCleanupGuard::default();

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_tree_timeout")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: build_grandchild_spawner_command(&pid_file),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 3,
    };

    let executor = LocalExecutor::new();
    let sink = Arc::new(RecordingSink::default());
    let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();
    let pid_file_for_task = pid_file.clone();

    let start = Instant::now();
    let (outcome, observed) = rt.block_on(async {
        let probe_task = tokio::spawn(async move {
            let pair = wait_for_spawned_pids(&pid_file_for_task, Duration::from_secs(3)).await?;
            let grandchild_alive_before = is_pid_alive(pair.1);
            Ok::<(u32, u32, bool), String>((pair.0, pair.1, grandchild_alive_before))
        });
        let exec_res = executor.execute(&req, CancelToken::new(), sink_dyn).await;
        let obs_res = probe_task.await;
        (exec_res, obs_res)
    });
    let wall = start.elapsed();

    let outcome = outcome?;
    let (script_parent_pid, grandchild_pid, grandchild_alive_before) =
        observed.map_err(|err| format!("timeout probe task join failed: {err}"))??;

    let os_pid = outcome.os_pid.ok_or("expected spawned child os_pid")?;
    cleanup.track(os_pid);
    cleanup.track(script_parent_pid);
    cleanup.track(grandchild_pid);

    assert_eq!(outcome.termination, ExecTermination::TimedOut);
    assert_eq!(outcome.exit_code, None);
    assert!(grandchild_alive_before);
    assert!(wall < Duration::from_secs(12));
    assert!(wait_until_pid_dead(os_pid, Duration::from_secs(3)));
    assert!(wait_until_pid_dead(
        script_parent_pid,
        Duration::from_secs(3)
    ));
    assert!(wait_until_pid_dead(grandchild_pid, Duration::from_secs(3)));
    Ok(())
}

#[test]
fn local_executor_kills_grandchild_process_tree_on_future_drop() -> Result<(), Box<dyn Error>> {
    assert!(is_pid_alive(std::process::id()));

    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("tree_drop")?;
    let pid_file = workspace.path().join("pids_drop.txt");
    let mut cleanup = PidCleanupGuard::default();

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_tree_drop")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: build_grandchild_spawner_command(&pid_file),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };

    let executor = LocalExecutor::new();
    let sink = Arc::new(RecordingSink::default());
    let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

    let start = Instant::now();
    let (script_parent_pid, grandchild_pid, grandchild_alive_before) = rt.block_on(async {
        let mut exec_fut = pin!(executor.execute(&req, CancelToken::new(), sink_dyn));
        let mut wait_pids_fut = pin!(wait_for_spawned_pids(&pid_file, Duration::from_secs(10)));
        poll_fn(|cx| {
            if let Poll::Ready(res) = exec_fut.as_mut().poll(cx) {
                return Poll::Ready(Err(format!(
                    "executor exited before grandchild spawned: {res:?}"
                )));
            }
            if let Poll::Ready(res) = wait_pids_fut.as_mut().poll(cx) {
                return Poll::Ready(res.map(|(p, g)| (p, g, is_pid_alive(g))));
            }
            Poll::Pending
        })
        .await
    })?;
    let wall = start.elapsed();

    for pid in sink.recorded_pids() {
        cleanup.track(pid);
    }
    cleanup.track(script_parent_pid);
    cleanup.track(grandchild_pid);

    assert!(grandchild_alive_before);
    assert!(wall < Duration::from_secs(12));
    for pid in sink.recorded_pids() {
        assert!(wait_until_pid_dead(pid, Duration::from_secs(3)));
    }
    assert!(wait_until_pid_dead(
        script_parent_pid,
        Duration::from_secs(3)
    ));
    assert!(wait_until_pid_dead(grandchild_pid, Duration::from_secs(3)));
    Ok(())
}

#[test]
fn local_executor_runs_argv_without_shell_injection_and_captures_both_streams()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("local_streams")?;
    let nested = workspace.path().join("sub_run");
    std::fs::create_dir_all(&nested)?;

    let injected_stdout = "literal; echo SHELL_INJECTED && $(uname) | cat `id`";
    let injected_stderr = "err_literal; echo ERR_INJECTED & %PATH%";
    let env_key = "SIFTRUN_EXEC_UNIT_ENV";
    let env_val = "ok_value_42";

    let mut env = BTreeMap::new();
    env.insert(env_key.to_owned(), env_val.to_owned());

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_local_streams")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: "sub_run".to_owned(),
        command: build_echo_both_streams_command(injected_stdout, injected_stderr, env_key),
        env,
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };

    let executor = LocalExecutor::new();
    assert_eq!(executor.target_kind(), ExecTargetKind::Local);

    let sink = Arc::new(RecordingSink::default());
    let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();
    let outcome = rt.block_on(executor.execute(&req, CancelToken::new(), sink_dyn))?;

    assert_eq!(outcome.termination, ExecTermination::Completed);
    assert_eq!(outcome.exit_code, Some(0));
    let pid = outcome.os_pid.ok_or("expected spawned child pid")?;
    assert_eq!(sink.recorded_pids(), vec![pid]);

    let captured_stdout = sink.stdout_string();
    let captured_stderr = sink.stderr_string();
    assert_eq!(captured_stdout, format!("{injected_stdout}|{env_val}"));
    assert_eq!(captured_stderr, injected_stderr);
    assert!(!captured_stdout.contains("SHELL_INJECTED\n"));
    Ok(())
}

#[test]
fn local_executor_rejects_cwd_path_traversal_outside_workspace() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let parent = TempDirGuard::new("traversal_root")?;
    let workspace = parent.path().join("workspace");
    let outside = parent.path().join("outside_secret");
    std::fs::create_dir_all(&workspace)?;
    std::fs::create_dir_all(&outside)?;

    let executor = LocalExecutor::new();
    let sink: Arc<dyn LogStreamSink> = Arc::new(RecordingSink::default());

    for bad_cwd in [
        "../outside_secret",
        "nested/../../outside_secret",
        "/etc",
        "C:\\Windows",
    ] {
        let req = ExecRequest {
            exp_id: ExperimentId::new("exp_traversal")?,
            workspace_root: workspace.clone(),
            cwd_rel: bad_cwd.to_owned(),
            command: build_long_running_command(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 10,
        };
        let err = rt
            .block_on(executor.execute(&req, CancelToken::new(), Arc::clone(&sink)))
            .err()
            .ok_or("expected traversal error")?;
        assert_eq!(err.code(), ErrorCode::PathTraversalDenied);
    }

    let symlink_path = workspace.join("escape_link");
    #[cfg(unix)]
    let symlink_created = std::os::unix::fs::symlink(&outside, &symlink_path).is_ok();
    #[cfg(windows)]
    let symlink_created = std::os::windows::fs::symlink_dir(&outside, &symlink_path).is_ok();

    if symlink_created {
        let err = resolve_workspace_cwd(&workspace, "escape_link")
            .err()
            .ok_or("expected symlink escape denial")?;
        assert_eq!(err.code(), ErrorCode::PathTraversalDenied);

        let req = ExecRequest {
            exp_id: ExperimentId::new("exp_symlink_escape")?,
            workspace_root: workspace,
            cwd_rel: "escape_link".to_owned(),
            command: build_long_running_command(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 10,
        };
        let exec_err = rt
            .block_on(executor.execute(&req, CancelToken::new(), sink))
            .err()
            .ok_or("expected symlink escape denial from LocalExecutor")?;
        assert_eq!(exec_err.code(), ErrorCode::PathTraversalDenied);
    }

    Ok(())
}

#[test]
fn local_executor_terminates_process_on_timeout() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("timeout")?;

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_timeout")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: build_long_running_command(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 1,
    };

    let executor = LocalExecutor::new();
    let sink: Arc<dyn LogStreamSink> = Arc::new(RecordingSink::default());
    let start = Instant::now();
    let outcome = rt.block_on(executor.execute(&req, CancelToken::new(), sink))?;
    let wall = start.elapsed();

    assert_eq!(outcome.termination, ExecTermination::TimedOut);
    assert_eq!(outcome.exit_code, None);
    assert!(outcome.os_pid.is_some());
    assert!(wall < Duration::from_secs(10));
    Ok(())
}

#[test]
fn local_executor_terminates_process_on_cancel_token() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("cancel")?;

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_cancel")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: build_long_running_command(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 60,
    };

    let executor = LocalExecutor::new();
    let sink: Arc<dyn LogStreamSink> = Arc::new(RecordingSink::default());
    let cancel = CancelToken::new();
    let trigger = cancel.clone();

    let start = Instant::now();
    let outcome = rt.block_on(async {
        let cancel_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            trigger.cancel();
        });
        let result = executor.execute(&req, cancel, sink).await;
        let _ = cancel_task.await;
        result
    })?;
    let wall = start.elapsed();

    assert_eq!(outcome.termination, ExecTermination::Cancelled);
    assert_eq!(outcome.exit_code, None);
    assert!(outcome.os_pid.is_some());
    assert!(wall < Duration::from_secs(10));
    Ok(())
}

#[test]
fn local_executor_honors_pre_cancelled_token_and_validates_inputs() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("local_validation")?;
    let executor = LocalExecutor::new();
    let sink: Arc<dyn LogStreamSink> = Arc::new(RecordingSink::default());

    let pre_cancelled = CancelToken::new();
    pre_cancelled.cancel();
    let req_cancel = ExecRequest {
        exp_id: ExperimentId::new("exp_pre_cancel")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: build_long_running_command(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 10,
    };
    let outcome = rt.block_on(executor.execute(&req_cancel, pre_cancelled, Arc::clone(&sink)))?;
    assert_eq!(outcome.termination, ExecTermination::Cancelled);
    assert_eq!(outcome.os_pid, None);

    let req_empty = ExecRequest {
        exp_id: ExperimentId::new("exp_empty_cmd")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: Vec::new(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 10,
    };
    let err_empty = rt
        .block_on(executor.execute(&req_empty, CancelToken::new(), Arc::clone(&sink)))
        .err()
        .ok_or("expected empty command rejection")?;
    assert_eq!(err_empty.code(), ErrorCode::InvalidInput);

    let req_wrong_target = ExecRequest {
        exp_id: ExperimentId::new("exp_wrong_target")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: build_long_running_command(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Ssh {
            profile: "gpu".to_owned(),
        },
        timeout_secs: 10,
    };
    let err_target = rt
        .block_on(executor.execute(&req_wrong_target, CancelToken::new(), sink))
        .err()
        .ok_or("expected target mismatch error")?;
    assert_eq!(err_target.code(), ErrorCode::InvalidInput);
    Ok(())
}

#[test]
fn local_executor_streams_large_concurrent_output_and_nonzero_exit() -> Result<(), Box<dyn Error>> {
    let Some(python) = find_python_binary() else {
        return Ok(());
    };
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("large_streams")?;

    let script = "import sys; chunk = 'X' * 4096; err_chunk = 'E' * 4096\nfor _ in range(32):\n    sys.stdout.write(chunk)\n    sys.stderr.write(err_chunk)\nsys.stdout.flush()\nsys.stderr.flush()\nsys.exit(7)\n";

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_large_streams")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: vec![python, "-c".to_owned(), script.to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };

    let executor = LocalExecutor::new();
    let sink = Arc::new(RecordingSink::default());
    let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();
    let outcome = rt.block_on(executor.execute(&req, CancelToken::new(), sink_dyn))?;

    assert_eq!(outcome.termination, ExecTermination::Completed);
    assert_eq!(outcome.exit_code, Some(7));
    assert_eq!(sink.stdout_string().len(), 4096 * 32);
    assert_eq!(sink.stderr_string().len(), 4096 * 32);
    Ok(())
}

fn build_multi_megabyte_dual_stream_command(
    blocks_per_stream: usize,
    block_bytes: usize,
) -> Vec<String> {
    if let Some(python) = find_python_binary() {
        let script = concat!(
            "import sys, threading\n",
            "blocks = int(sys.argv[1])\n",
            "block_size = int(sys.argv[2])\n",
            "barrier = threading.Barrier(2)\n",
            "errors = []\n",
            "def write_all(stream, data):\n",
            "    view = memoryview(data)\n",
            "    offset = 0\n",
            "    while offset < len(view):\n",
            "        written = stream.write(view[offset:])\n",
            "        if not written:\n",
            "            raise RuntimeError('short write on pipe')\n",
            "        offset += written\n",
            "def pump(stream, prefix, fill):\n",
            "    try:\n",
            "        barrier.wait()\n",
            "        pad = fill * (block_size - 9)\n",
            "        for i in range(blocks):\n",
            "            header = f'{prefix}{i:04d}:'.encode('ascii')\n",
            "            write_all(stream, header + pad + b'\\n')\n",
            "        stream.flush()\n",
            "    except BaseException as exc:\n",
            "        errors.append(exc)\n",
            "t_out = threading.Thread(target=pump, args=(sys.stdout.buffer, 'OUT', b'O'))\n",
            "t_err = threading.Thread(target=pump, args=(sys.stderr.buffer, 'ERR', b'E'))\n",
            "t_out.start()\n",
            "t_err.start()\n",
            "t_out.join()\n",
            "t_err.join()\n",
            "if errors:\n",
            "    raise errors[0]\n",
        );
        return vec![
            python,
            "-c".to_owned(),
            script.to_owned(),
            blocks_per_stream.to_string(),
            block_bytes.to_string(),
        ];
    }

    #[cfg(unix)]
    {
        let shell_script = concat!(
            "blocks=\"$1\"; bsize=\"$2\"; padlen=$((bsize - 9)); ",
            "pump() { ",
            "  prefix=\"$1\"; fill=\"$2\"; ",
            "  awk -v n=\"$blocks\" -v p=\"$prefix\" -v f=\"$fill\" -v plen=\"$padlen\" 'BEGIN { ",
            "    pad = \"\"; for (k = 0; k < plen; k++) pad = pad f; ",
            "    for (i = 0; i < n; i++) printf \"%s%04d:%s\\n\", p, i, pad; ",
            "  }'; ",
            "}; ",
            "pump OUT O & p1=$!; ",
            "pump ERR E >&2 & p2=$!; ",
            "wait \"$p1\" && wait \"$p2\"",
        );
        vec![
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            shell_script.to_owned(),
            "--".to_owned(),
            blocks_per_stream.to_string(),
            block_bytes.to_string(),
        ]
    }

    #[cfg(windows)]
    {
        let ps_script = concat!(
            "param([int]$blocks,[int]$bsize); ",
            "$out = [Console]::OpenStandardOutput(); ",
            "$err = [Console]::OpenStandardError(); ",
            "$padO = [string]::new([char]'O', $bsize - 9); ",
            "$padE = [string]::new([char]'E', $bsize - 9); ",
            "$enc = [Text.Encoding]::ASCII; ",
            "for ($i = 0; $i -lt $blocks; $i++) { ",
            "  $bo = $enc.GetBytes(('OUT{0:D4}:{1}`n' -f $i, $padO)); ",
            "  $be = $enc.GetBytes(('ERR{0:D4}:{1}`n' -f $i, $padE)); ",
            "  $out.Write($bo, 0, $bo.Length); ",
            "  $err.Write($be, 0, $be.Length); ",
            "} ",
            "$out.Flush(); $err.Flush()",
        );
        vec![
            "powershell.exe".to_owned(),
            "-NoProfile".to_owned(),
            "-NonInteractive".to_owned(),
            "-Command".to_owned(),
            ps_script.to_owned(),
            blocks_per_stream.to_string(),
            block_bytes.to_string(),
        ]
    }
}

fn assert_expected_stream_blocks(
    actual: &[u8],
    prefix: &str,
    fill: u8,
    blocks_per_stream: usize,
    block_bytes: usize,
) {
    assert_eq!(actual.len(), blocks_per_stream * block_bytes);
    let mut chunks = actual.chunks_exact(block_bytes);
    assert!(chunks.remainder().is_empty());
    let mut expected_block = vec![fill; block_bytes];
    expected_block[block_bytes - 1] = b'\n';
    for (idx, chunk) in chunks.by_ref().enumerate() {
        let header = format!("{prefix}{idx:04}:");
        let header_bytes = header.as_bytes();
        expected_block[..header_bytes.len()].copy_from_slice(header_bytes);
        assert_eq!(chunk, expected_block.as_slice());
    }
}

#[test]
fn local_executor_streams_multi_megabyte_output_without_loss() -> Result<(), Box<dyn Error>> {
    const BLOCKS_PER_STREAM: usize = 24;
    const BLOCK_BYTES: usize = 65_536;
    const EXPECTED_STREAM_BYTES: usize = BLOCKS_PER_STREAM * BLOCK_BYTES;

    const { assert!(siftrun_exec::local::STREAM_READ_BUFFER_BYTES == 65_536) };
    const { assert!(EXPECTED_STREAM_BYTES * 2 >= 2 * 1024 * 1024) };

    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("multi_mb_dual_streams")?;

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_multi_mb_dual_streams")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: build_multi_megabyte_dual_stream_command(BLOCKS_PER_STREAM, BLOCK_BYTES),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };

    let executor = LocalExecutor::new();
    let sink = Arc::new(RecordingSink::default());
    let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

    let start = Instant::now();
    let outcome = rt.block_on(executor.execute(&req, CancelToken::new(), sink_dyn))?;
    let wall = start.elapsed();

    assert_eq!(outcome.termination, ExecTermination::Completed);
    assert_eq!(outcome.exit_code, Some(0));
    assert!(outcome.os_pid.is_some());
    assert!(wall < Duration::from_secs(20));

    let stdout_bytes = sink.stdout_bytes();
    let stderr_bytes = sink.stderr_bytes();
    assert_eq!(stdout_bytes.len(), EXPECTED_STREAM_BYTES);
    assert_eq!(stderr_bytes.len(), EXPECTED_STREAM_BYTES);
    assert_eq!(
        stdout_bytes.len().saturating_add(stderr_bytes.len()),
        EXPECTED_STREAM_BYTES * 2
    );

    assert_expected_stream_blocks(&stdout_bytes, "OUT", b'O', BLOCKS_PER_STREAM, BLOCK_BYTES);
    assert_expected_stream_blocks(&stderr_bytes, "ERR", b'E', BLOCKS_PER_STREAM, BLOCK_BYTES);
    Ok(())
}

#[test]
fn ssh_command_quoting_escapes_metacharacters_safely() -> Result<(), Box<dyn Error>> {
    assert_eq!(posix_shell_quote("")?, "''");
    assert_eq!(posix_shell_quote("plain")?, "'plain'");
    assert_eq!(posix_shell_quote("it's")?, "'it'\\''s'");
    assert_eq!(posix_shell_quote("'")?, "''\\'''");
    assert_eq!(
        posix_shell_quote("$(rm -rf /); echo `id` | $HOME \"q\" \\ * ?")?,
        "'$(rm -rf /); echo `id` | $HOME \"q\" \\ * ?'"
    );
    assert_eq!(
        posix_shell_quote("bad\0nul").err().map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );

    let mut env = BTreeMap::new();
    env.insert("CUDA_VISIBLE_DEVICES".to_owned(), "0,1".to_owned());
    env.insert("PROMPT_TAG".to_owned(), "o'brien; $(whoami)".to_owned());

    let cmd = vec![
        "python3".to_owned(),
        "train.py".to_owned(),
        "--note".to_owned(),
        "a; rm -rf / && 'quoted'".to_owned(),
    ];

    let built = build_remote_exec_command("/workspace/siftrun", "runs/exp_1", &env, &cmd)?;
    assert_eq!(
        built,
        "cd -- '/workspace/siftrun/runs/exp_1' && export CUDA_VISIBLE_DEVICES='0,1' PROMPT_TAG='o'\\''brien; $(whoami)' && exec -- 'python3' 'train.py' '--note' 'a; rm -rf / && '\\''quoted'\\'''"
    );

    let mut bad_env = BTreeMap::new();
    bad_env.insert("BAD;KEY".to_owned(), "1".to_owned());
    assert_eq!(
        build_remote_exec_command("/workspace", ".", &bad_env, &cmd)
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::InvalidInput)
    );

    assert_eq!(
        build_remote_exec_command("/workspace", "../escape", &BTreeMap::new(), &cmd)
            .err()
            .map(|e| e.code()),
        Some(ErrorCode::PathTraversalDenied)
    );

    Ok(())
}

#[test]
fn ssh_build_remote_exec_command_allows_bare_absolute_and_in_workspace_relative_programs()
-> Result<(), Box<dyn Error>> {
    let empty_env = BTreeMap::new();

    for (cwd_rel, program, expected_cd) in [
        (".", "python", "cd -- '/workspace/siftrun'"),
        (".", "python3", "cd -- '/workspace/siftrun'"),
        ("exp_sub", "torchrun", "cd -- '/workspace/siftrun/exp_sub'"),
        ("exp_sub", "bash", "cd -- '/workspace/siftrun/exp_sub'"),
        ("exp_sub", "env", "cd -- '/workspace/siftrun/exp_sub'"),
        (".", "/usr/bin/python3", "cd -- '/workspace/siftrun'"),
        (
            "exp_sub",
            "/opt/conda/bin/python",
            "cd -- '/workspace/siftrun/exp_sub'",
        ),
        (".", "./run.sh", "cd -- '/workspace/siftrun'"),
        (".", "scripts/train.sh", "cd -- '/workspace/siftrun'"),
        (".", ".venv/bin/python", "cd -- '/workspace/siftrun'"),
        ("exp_sub", "./run.sh", "cd -- '/workspace/siftrun/exp_sub'"),
        (
            "exp_sub",
            "../shared/run.sh",
            "cd -- '/workspace/siftrun/exp_sub'",
        ),
        (
            "exp_sub",
            "./sub/../shared/run.sh",
            "cd -- '/workspace/siftrun/exp_sub'",
        ),
        ("a/b", "../../top.sh", "cd -- '/workspace/siftrun/a/b'"),
        (
            "a/b",
            "../../scripts/train.sh",
            "cd -- '/workspace/siftrun/a/b'",
        ),
    ] {
        let cmd = vec![program.to_owned(), "--flag".to_owned()];
        let built = build_remote_exec_command("/workspace/siftrun", cwd_rel, &empty_env, &cmd)?;
        assert_eq!(
            built,
            format!("{expected_cd} && exec -- '{program}' '--flag'"),
            "cwd_rel='{cwd_rel}', program='{program}'"
        );
    }

    Ok(())
}

#[test]
fn ssh_build_remote_exec_command_rejects_relative_executable_traversal()
-> Result<(), Box<dyn Error>> {
    let empty_env = BTreeMap::new();

    for (cwd_rel, program) in [
        (".", ".."),
        (".", "./.."),
        (".", "../outside.sh"),
        (".", "sub/../../outside.sh"),
        ("exp_sub", "../../outside/evil.sh"),
        ("exp_sub", "../../"),
        ("exp_sub", "../../workspace/exp_sub/run.sh"),
        ("exp_sub", "sub/../../../outside/evil.sh"),
        ("a/b", "../../../outside.sh"),
    ] {
        let cmd = vec![program.to_owned()];
        let err = build_remote_exec_command("/workspace/siftrun", cwd_rel, &empty_env, &cmd)
            .err()
            .ok_or_else(|| {
                format!("expected PathTraversalDenied for cwd_rel='{cwd_rel}', program='{program}'")
            })?;
        assert_eq!(
            err.code(),
            ErrorCode::PathTraversalDenied,
            "cwd_rel='{cwd_rel}', program='{program}'"
        );
    }

    Ok(())
}

#[test]
fn ssh_build_remote_exec_command_rejects_invalid_remote_program_inputs()
-> Result<(), Box<dyn Error>> {
    let empty_env = BTreeMap::new();

    for (cwd_rel, program) in [
        (".", ""),
        (".", "   "),
        (".", "python\0bad"),
        (".", "./run\0.sh"),
        (".", "."),
        (".", "./"),
        (".", "scripts/"),
        (".", r".\run.sh"),
        (".", r"sub\run.sh"),
        (".", "sub/."),
        (".", "a/.."),
        (".", "a/b/.."),
        (".", "/"),
        (".", "/usr/bin/"),
        (".", r"/usr/bin\"),
        ("exp_sub", ""),
        ("exp_sub", "   "),
        ("exp_sub", "python\0bad"),
        ("exp_sub", "./run\0.sh"),
        ("exp_sub", "."),
        ("exp_sub", ".."),
        ("exp_sub", "./"),
        ("exp_sub", "scripts/"),
        ("exp_sub", r".\run.sh"),
        ("exp_sub", "sub/."),
        ("exp_sub", "a/.."),
        ("exp_sub", "a/b/.."),
        ("exp_sub", "./.."),
        ("exp_sub", "/"),
        ("exp_sub", "/usr/bin/"),
        ("exp_sub", r"/usr/bin\"),
    ] {
        let cmd = vec![program.to_owned()];
        let err = build_remote_exec_command("/workspace/siftrun", cwd_rel, &empty_env, &cmd)
            .err()
            .ok_or_else(|| {
                format!("expected InvalidInput for cwd_rel='{cwd_rel}', program='{program}'")
            })?;
        assert_eq!(
            err.code(),
            ErrorCode::InvalidInput,
            "cwd_rel='{cwd_rel}', program='{program}'"
        );
    }

    Ok(())
}

#[cfg(feature = "ssh")]
#[test]
fn ssh_executor_feature_compiles_and_rejects_invalid_profile_cleanly() -> Result<(), Box<dyn Error>>
{
    use siftrun_core::SshProfileConfig;
    use siftrun_exec::{
        HostKeyDecision, HostKeyVerifier, KnownHostsFileVerifier, SSH_FEATURE_ENABLED, SshExecutor,
    };

    const { assert!(SSH_FEATURE_ENABLED) };

    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("ssh_invalid_profile")?;
    let sink: Arc<dyn LogStreamSink> = Arc::new(RecordingSink::default());

    let mut profiles = BTreeMap::new();
    profiles.insert(
        "broken_host".to_owned(),
        SshProfileConfig {
            host: "   ".to_owned(),
            port: 22,
            user: "researcher".to_owned(),
            key_path: workspace.path().join("id_ed25519"),
            known_hosts_path: workspace.path().join("known_hosts"),
            remote_workdir: "/workspace".to_owned(),
        },
    );
    profiles.insert(
        "missing_key".to_owned(),
        SshProfileConfig {
            host: "gpu.example.internal".to_owned(),
            port: 22,
            user: "researcher".to_owned(),
            key_path: workspace.path().join("does_not_exist_id_ed25519"),
            known_hosts_path: workspace.path().join("known_hosts"),
            remote_workdir: "/workspace".to_owned(),
        },
    );

    let executor = SshExecutor::new(profiles);
    assert_eq!(executor.target_kind(), ExecTargetKind::Ssh);

    let req_missing_profile = ExecRequest {
        exp_id: ExperimentId::new("exp_ssh_missing")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: vec!["echo".to_owned(), "hi".to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Ssh {
            profile: "nonexistent".to_owned(),
        },
        timeout_secs: 30,
    };
    let err_missing = rt
        .block_on(executor.execute(&req_missing_profile, CancelToken::new(), Arc::clone(&sink)))
        .err()
        .ok_or("expected missing ssh profile error")?;
    assert_eq!(err_missing.code(), ErrorCode::NotFound);

    let req_broken_host = ExecRequest {
        exp_id: ExperimentId::new("exp_ssh_broken_host")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: vec!["echo".to_owned(), "hi".to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Ssh {
            profile: "broken_host".to_owned(),
        },
        timeout_secs: 30,
    };
    let err_broken = rt
        .block_on(executor.execute(&req_broken_host, CancelToken::new(), Arc::clone(&sink)))
        .err()
        .ok_or("expected invalid ssh host error")?;
    assert_eq!(err_broken.code(), ErrorCode::InvalidInput);

    let req_missing_key = ExecRequest {
        exp_id: ExperimentId::new("exp_ssh_missing_key")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: vec!["echo".to_owned(), "hi".to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Ssh {
            profile: "missing_key".to_owned(),
        },
        timeout_secs: 30,
    };
    let err_key = rt
        .block_on(executor.execute(&req_missing_key, CancelToken::new(), Arc::clone(&sink)))
        .err()
        .ok_or("expected missing key failure")?;
    assert_eq!(err_key.code(), ErrorCode::ExecutionFailure);

    let req_wrong_target = ExecRequest {
        exp_id: ExperimentId::new("exp_ssh_wrong_target")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: vec!["echo".to_owned(), "hi".to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };
    let err_wrong_target = rt
        .block_on(executor.execute(&req_wrong_target, CancelToken::new(), sink))
        .err()
        .ok_or("expected wrong target error")?;
    assert_eq!(err_wrong_target.code(), ErrorCode::InvalidInput);

    let key_a_openssh = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl host-a@example";
    let key_b_openssh = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIN0itfGJ0lQ0n4M3z8x3K3m1M3e4H5m6N7p8Q9r0S1t2 host-b@example";
    let key_a = russh::keys::PublicKey::from_openssh(key_a_openssh)?;
    let key_b = russh::keys::PublicKey::from_openssh(key_b_openssh)?;
    let server_key_a = russh::keys::PublicKeyOrCertificate::from(key_a);
    let server_key_b = russh::keys::PublicKeyOrCertificate::from(key_b);

    let verifier = KnownHostsFileVerifier;
    let missing_known_hosts = workspace.path().join("no_known_hosts");
    let decision_missing =
        verifier.verify_host_key("gpu.internal", 22, &missing_known_hosts, &server_key_a)?;
    assert!(matches!(decision_missing, HostKeyDecision::Reject { .. }));

    let known_hosts_file = workspace.path().join("known_hosts");
    std::fs::write(
        &known_hosts_file,
        format!("gpu.internal {key_a_openssh}\n[gpu.internal]:2222 {key_a_openssh}\n"),
    )?;

    let decision_known =
        verifier.verify_host_key("gpu.internal", 22, &known_hosts_file, &server_key_a)?;
    assert_eq!(decision_known, HostKeyDecision::Accept);

    let decision_alt_port =
        verifier.verify_host_key("gpu.internal", 2222, &known_hosts_file, &server_key_a)?;
    assert_eq!(decision_alt_port, HostKeyDecision::Accept);

    let decision_unknown_host =
        verifier.verify_host_key("other.internal", 22, &known_hosts_file, &server_key_a)?;
    assert!(matches!(
        decision_unknown_host,
        HostKeyDecision::Reject { .. }
    ));

    let decision_mismatch =
        verifier.verify_host_key("gpu.internal", 22, &known_hosts_file, &server_key_b)?;
    assert!(matches!(decision_mismatch, HostKeyDecision::Reject { .. }));

    Ok(())
}

fn build_read_two_env_vars_command(key_a: &str, key_b: &str) -> Vec<String> {
    if let Some(python) = find_python_binary() {
        return vec![
            python,
            "-c".to_owned(),
            "import os,sys; sys.stdout.write(os.environ.get(sys.argv[1], '') + '|' + os.environ.get(sys.argv[2], ''))"
                .to_owned(),
            key_a.to_owned(),
            key_b.to_owned(),
        ];
    }

    #[cfg(unix)]
    {
        vec![
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            format!("printf '%s|%s' \"${{{key_a}}}\" \"${{{key_b}}}\""),
        ]
    }

    #[cfg(windows)]
    {
        vec![
            "powershell.exe".to_owned(),
            "-NoProfile".to_owned(),
            "-NonInteractive".to_owned(),
            "-Command".to_owned(),
            "param($a,$b); [Console]::Out.Write(([Environment]::GetEnvironmentVariable($a) + '|' + [Environment]::GetEnvironmentVariable($b)))"
                .to_owned(),
            key_a.to_owned(),
            key_b.to_owned(),
        ]
    }
}

#[test]
fn local_executor_defaults_python_streaming_env_and_honors_overrides() -> Result<(), Box<dyn Error>>
{
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("python_stream_env")?;
    let executor = LocalExecutor::new();
    let command = build_read_two_env_vars_command("PYTHONUNBUFFERED", "PYTHONIOENCODING");

    let default_req = ExecRequest {
        exp_id: ExperimentId::new("exp_env_default")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: command.clone(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };
    let default_sink = Arc::new(RecordingSink::default());
    let default_outcome =
        rt.block_on(executor.execute(&default_req, CancelToken::new(), default_sink.clone()))?;
    assert_eq!(default_outcome.termination, ExecTermination::Completed);
    assert_eq!(default_outcome.exit_code, Some(0));
    assert_eq!(default_sink.stdout_string(), "1|utf-8");

    let mut full_override_env = BTreeMap::new();
    full_override_env.insert("PYTHONUNBUFFERED".to_owned(), "0".to_owned());
    full_override_env.insert("PYTHONIOENCODING".to_owned(), "ascii".to_owned());
    let override_req = ExecRequest {
        exp_id: ExperimentId::new("exp_env_override")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: command.clone(),
        env: full_override_env,
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };
    let override_sink = Arc::new(RecordingSink::default());
    let override_outcome =
        rt.block_on(executor.execute(&override_req, CancelToken::new(), override_sink.clone()))?;
    assert_eq!(override_outcome.termination, ExecTermination::Completed);
    assert_eq!(override_outcome.exit_code, Some(0));
    assert_eq!(override_sink.stdout_string(), "0|ascii");

    let mut partial_override_env = BTreeMap::new();
    partial_override_env.insert("PYTHONUNBUFFERED".to_owned(), "0".to_owned());
    let partial_req = ExecRequest {
        exp_id: ExperimentId::new("exp_env_partial_override")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: command.clone(),
        env: partial_override_env,
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };
    let partial_sink = Arc::new(RecordingSink::default());
    let partial_outcome =
        rt.block_on(executor.execute(&partial_req, CancelToken::new(), partial_sink.clone()))?;
    assert_eq!(partial_outcome.termination, ExecTermination::Completed);
    assert_eq!(partial_outcome.exit_code, Some(0));
    assert_eq!(partial_sink.stdout_string(), "0|utf-8");

    #[cfg(windows)]
    {
        let mut lower_override_env = BTreeMap::new();
        lower_override_env.insert("pythonunbuffered".to_owned(), "0".to_owned());
        lower_override_env.insert("pythonioencoding".to_owned(), "latin-1".to_owned());
        let lower_req = ExecRequest {
            exp_id: ExperimentId::new("exp_env_win_case_override")?,
            workspace_root: workspace.path().to_path_buf(),
            cwd_rel: ".".to_owned(),
            command,
            env: lower_override_env,
            target: ExecTargetSpec::Local,
            timeout_secs: 30,
        };
        let lower_sink = Arc::new(RecordingSink::default());
        let lower_outcome =
            rt.block_on(executor.execute(&lower_req, CancelToken::new(), lower_sink.clone()))?;
        assert_eq!(lower_outcome.termination, ExecTermination::Completed);
        assert_eq!(lower_outcome.exit_code, Some(0));
        assert_eq!(lower_sink.stdout_string(), "0|latin-1");
    }

    Ok(())
}

#[test]
fn local_executor_streams_unflushed_python_output_before_exit() -> Result<(), Box<dyn Error>> {
    let Some(python) = find_python_binary() else {
        return Ok(());
    };
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("python_live_stream")?;
    let expected_marker = "LIVE_UNFLUSHED|1|utf-8|\u{00b1}";
    let script = "import os, time\nprint(f'LIVE_UNFLUSHED|{os.environ.get(\"PYTHONUNBUFFERED\", \"\")}|{os.environ.get(\"PYTHONIOENCODING\", \"\")}|\\u00b1')\ntime.sleep(30)\n";

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_python_live_stream")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: vec![python, "-c".to_owned(), script.to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };

    let executor = LocalExecutor::new();
    let sink = Arc::new(RecordingSink::default());
    let sink_for_wait = Arc::clone(&sink);
    let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();
    let cancel = CancelToken::new();
    let trigger = cancel.clone();

    let start = Instant::now();
    let (outcome, saw_live_line) = rt.block_on(async {
        let watcher = tokio::spawn(async move {
            let observed = sink_for_wait
                .wait_for_stdout_substring(expected_marker, Duration::from_secs(10))
                .await;
            trigger.cancel();
            observed
        });
        let exec_res = executor.execute(&req, cancel, sink_dyn).await;
        let seen_res = watcher.await;
        (exec_res, seen_res)
    });
    let wall = start.elapsed();

    let outcome = outcome?;
    let saw_live_line = saw_live_line?;
    assert!(saw_live_line);
    assert_eq!(outcome.termination, ExecTermination::Cancelled);
    assert_eq!(outcome.exit_code, None);
    assert!(wall < Duration::from_secs(10));
    assert!(sink.stdout_string().contains(expected_marker));
    Ok(())
}

fn build_exit_code_command(code: i32) -> Vec<String> {
    if let Some(python) = find_python_binary() {
        return vec![
            python,
            "-c".to_owned(),
            format!("import sys; sys.exit({code})"),
        ];
    }

    #[cfg(unix)]
    {
        vec![
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            format!("exit {code}"),
        ]
    }

    #[cfg(windows)]
    {
        vec![
            "powershell.exe".to_owned(),
            "-NoProfile".to_owned(),
            "-NonInteractive".to_owned(),
            "-Command".to_owned(),
            format!("exit {code}"),
        ]
    }
}

#[test]
fn describe_crash_exit_code_and_signal_line_cover_posix_and_windows_codes() {
    let expected_cases = [
        (134, "SIGABRT"),
        (136, "SIGFPE"),
        (137, "SIGKILL (likely OOM killer)"),
        (139, "SIGSEGV (segmentation fault)"),
        (143, "SIGTERM"),
        (-1073741819, "STATUS_ACCESS_VIOLATION"),
        (-1073741571, "STATUS_STACK_OVERFLOW"),
        (-1073740791, "STATUS_STACK_BUFFER_OVERRUN"),
    ];
    for (code, desc) in expected_cases {
        assert_eq!(describe_crash_exit_code(code), Some(desc));
    }

    for normal_code in [0, 1, 2, 127, -1] {
        assert_eq!(describe_crash_exit_code(normal_code), None);
    }

    assert_eq!(
        format_signal_termination_line(9, 137),
        "[siftrun] terminated_by_signal: signal 9, exit_code 137 (SIGKILL (likely OOM killer))\n"
    );
    assert_eq!(
        format_signal_termination_line(11, 139),
        "[siftrun] terminated_by_signal: signal 11, exit_code 139 (SIGSEGV (segmentation fault))\n"
    );
    assert_eq!(
        format_signal_termination_line(6, 134),
        "[siftrun] terminated_by_signal: signal 6, exit_code 134 (SIGABRT)\n"
    );
    assert_eq!(
        format_signal_termination_line(10, 138),
        "[siftrun] terminated_by_signal: signal 10, exit_code 138\n"
    );
}

#[test]
fn local_executor_preserves_exit_code_137_without_extra_signal_line() -> Result<(), Box<dyn Error>>
{
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("exit_137")?;

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_exit_137")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: build_exit_code_command(137),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };

    let executor = LocalExecutor::new();
    let sink = Arc::new(RecordingSink::default());
    let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();
    let outcome = rt.block_on(executor.execute(&req, CancelToken::new(), sink_dyn))?;

    assert_eq!(outcome.termination, ExecTermination::Completed);
    assert_eq!(outcome.exit_code, Some(137));
    assert!(sink.stderr_string().is_empty());
    let pid = outcome.os_pid.ok_or("expected spawned child pid")?;
    assert!(wait_until_pid_dead(pid, Duration::from_secs(3)));
    Ok(())
}

#[cfg(unix)]
#[test]
fn local_executor_maps_unix_sigkill_to_137_and_emits_stderr_diagnostic()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("unix_sigkill")?;

    let command = if let Some(python) = find_python_binary() {
        vec![
            python,
            "-c".to_owned(),
            "import os, signal; os.kill(os.getpid(), signal.SIGKILL)".to_owned(),
        ]
    } else {
        vec![
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            "kill -KILL $$".to_owned(),
        ]
    };

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_unix_sigkill")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command,
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };

    let executor = LocalExecutor::new();
    let sink = Arc::new(RecordingSink::default());
    let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();
    let outcome = rt.block_on(executor.execute(&req, CancelToken::new(), sink_dyn))?;

    assert_eq!(outcome.termination, ExecTermination::Completed);
    assert_eq!(outcome.exit_code, Some(137));
    let stderr = sink.stderr_string();
    assert!(stderr.contains("terminated_by_signal"));
    assert!(stderr.contains("signal 9"));
    assert!(stderr.contains("exit_code 137"));
    assert!(stderr.contains("SIGKILL (likely OOM killer)"));
    let pid = outcome.os_pid.ok_or("expected spawned child pid")?;
    assert!(wait_until_pid_dead(pid, Duration::from_secs(3)));
    Ok(())
}

fn write_local_env_probe_script(
    dir: &Path,
    stem: &str,
) -> Result<(String, PathBuf), Box<dyn Error>> {
    #[cfg(windows)]
    {
        let filename = format!("{stem}.cmd");
        let path = dir.join(&filename);
        let content = concat!(
            "@echo off\r\n",
            "echo REL_OK^|%GIT_TERMINAL_PROMPT%^|%PIP_NO_INPUT%^|%PYTHONUNBUFFERED%^|%PYTHONIOENCODING%\r\n",
            "if exist local_marker.txt echo MARKER_PRESENT\r\n",
        );
        std::fs::write(&path, content)?;
        Ok((format!("./{filename}"), path))
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;

        let filename = format!("{stem}.sh");
        let path = dir.join(&filename);
        let content = concat!(
            "#!/bin/sh\n",
            "printf 'REL_OK|%s|%s|%s|%s\\n' \"$GIT_TERMINAL_PROMPT\" \"$PIP_NO_INPUT\" \"$PYTHONUNBUFFERED\" \"$PYTHONIOENCODING\"\n",
            "if [ -f local_marker.txt ]; then printf 'MARKER_PRESENT\\n'; fi\n",
        );
        std::fs::write(&path, content)?;
        let mut perms = std::fs::metadata(&path)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms)?;
        Ok((format!("./{filename}"), path))
    }
}

fn write_outside_escape_script(
    dir: &Path,
    stem: &str,
    sentinel: &Path,
) -> Result<String, Box<dyn Error>> {
    #[cfg(windows)]
    {
        let filename = format!("{stem}.cmd");
        let path = dir.join(&filename);
        let content = format!("@echo off\r\necho PWNED > \"{}\"\r\n", sentinel.display());
        std::fs::write(&path, content)?;
        Ok(format!("../../{filename}"))
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;

        let filename = format!("{stem}.sh");
        let path = dir.join(&filename);
        let content = format!("#!/bin/sh\nprintf 'PWNED\\n' > '{}'\n", sentinel.display());
        std::fs::write(&path, content)?;
        let mut perms = std::fs::metadata(&path)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms)?;
        Ok(format!("../../{filename}"))
    }
}

#[test]
fn local_executor_runs_relative_executable_in_cwd_rel_with_noninteractive_env_defaults()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("rel_exec_cwd")?;
    let exp_sub = workspace.path().join("exp_sub");
    std::fs::create_dir_all(&exp_sub)?;
    std::fs::write(exp_sub.join("local_marker.txt"), b"ok")?;
    let (rel_cmd, _script_path) = write_local_env_probe_script(&exp_sub, "run_local")?;

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_rel_exec_cwd")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: "exp_sub".to_owned(),
        command: vec![rel_cmd],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };

    let executor = LocalExecutor::new();
    let sink = Arc::new(RecordingSink::default());
    let outcome = rt.block_on(executor.execute(&req, CancelToken::new(), sink.clone()))?;

    assert_eq!(outcome.termination, ExecTermination::Completed);
    assert_eq!(outcome.exit_code, Some(0));
    let stdout = sink.stdout_string();
    assert!(stdout.contains("REL_OK|0|1|1|utf-8"), "stdout={stdout:?}");
    assert!(stdout.contains("MARKER_PRESENT"), "stdout={stdout:?}");
    assert!(
        sink.stderr_string().trim().is_empty(),
        "unexpected stderr={:?}",
        sink.stderr_string()
    );
    Ok(())
}

#[test]
fn local_executor_overrides_noninteractive_env_defaults() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("noninteractive_env")?;
    let executor = LocalExecutor::new();
    let command = build_read_two_env_vars_command("GIT_TERMINAL_PROMPT", "PIP_NO_INPUT");

    let default_req = ExecRequest {
        exp_id: ExperimentId::new("exp_ni_default")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: command.clone(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };
    let default_sink = Arc::new(RecordingSink::default());
    let default_outcome =
        rt.block_on(executor.execute(&default_req, CancelToken::new(), default_sink.clone()))?;
    assert_eq!(default_outcome.termination, ExecTermination::Completed);
    assert_eq!(default_outcome.exit_code, Some(0));
    assert_eq!(default_sink.stdout_string(), "0|1");

    let mut override_env = BTreeMap::new();
    override_env.insert("GIT_TERMINAL_PROMPT".to_owned(), "1".to_owned());
    override_env.insert("PIP_NO_INPUT".to_owned(), "0".to_owned());
    let override_req = ExecRequest {
        exp_id: ExperimentId::new("exp_ni_override")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: command.clone(),
        env: override_env,
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };
    let override_sink = Arc::new(RecordingSink::default());
    let override_outcome =
        rt.block_on(executor.execute(&override_req, CancelToken::new(), override_sink.clone()))?;
    assert_eq!(override_outcome.termination, ExecTermination::Completed);
    assert_eq!(override_outcome.exit_code, Some(0));
    assert_eq!(override_sink.stdout_string(), "1|0");

    #[cfg(windows)]
    {
        let mut lower_env = BTreeMap::new();
        lower_env.insert("git_terminal_prompt".to_owned(), "1".to_owned());
        lower_env.insert("pip_no_input".to_owned(), "0".to_owned());
        let lower_req = ExecRequest {
            exp_id: ExperimentId::new("exp_ni_win_case")?,
            workspace_root: workspace.path().to_path_buf(),
            cwd_rel: ".".to_owned(),
            command,
            env: lower_env,
            target: ExecTargetSpec::Local,
            timeout_secs: 30,
        };
        let lower_sink = Arc::new(RecordingSink::default());
        let lower_outcome =
            rt.block_on(executor.execute(&lower_req, CancelToken::new(), lower_sink.clone()))?;
        assert_eq!(lower_outcome.termination, ExecTermination::Completed);
        assert_eq!(lower_outcome.exit_code, Some(0));
        assert_eq!(lower_sink.stdout_string(), "1|0");
    }

    Ok(())
}

#[test]
fn local_executor_rejects_relative_executable_traversal_without_spawning()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let parent = TempDirGuard::new("rel_exec_escape")?;
    let workspace = parent.path().join("workspace");
    let exp_sub = workspace.join("exp_sub");
    std::fs::create_dir_all(&exp_sub)?;

    let sentinel = parent.path().join("pwned.txt");
    let escape_cmd = write_outside_escape_script(parent.path(), "outside_escape", &sentinel)?;

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_rel_exec_escape")?,
        workspace_root: workspace,
        cwd_rel: "exp_sub".to_owned(),
        command: vec![escape_cmd],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 15,
    };

    let executor = LocalExecutor::new();
    let sink: Arc<dyn LogStreamSink> = Arc::new(RecordingSink::default());
    let err = rt
        .block_on(executor.execute(&req, CancelToken::new(), sink))
        .err()
        .ok_or("expected path traversal denial for relative executable")?;
    assert_eq!(err.code(), ErrorCode::PathTraversalDenied);
    assert!(!sentinel.exists());
    Ok(())
}

#[test]
fn local_executor_runs_bare_and_absolute_commands_in_cwd_rel() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("bare_and_abs")?;
    let exp_sub = workspace.path().join("exp_sub");
    std::fs::create_dir_all(&exp_sub)?;
    std::fs::write(exp_sub.join("local_marker.txt"), b"ok")?;
    let (_rel_cmd, script_path) = write_local_env_probe_script(&exp_sub, "abs_probe")?;
    let abs_script = strip_windows_verbatim_prefix(&std::fs::canonicalize(&script_path)?);

    let executor = LocalExecutor::new();

    let bare_req = ExecRequest {
        exp_id: ExperimentId::new("exp_bare_cmd")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: "exp_sub".to_owned(),
        command: build_read_two_env_vars_command("GIT_TERMINAL_PROMPT", "PIP_NO_INPUT"),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };
    let bare_sink = Arc::new(RecordingSink::default());
    let bare_outcome =
        rt.block_on(executor.execute(&bare_req, CancelToken::new(), bare_sink.clone()))?;
    assert_eq!(bare_outcome.termination, ExecTermination::Completed);
    assert_eq!(bare_outcome.exit_code, Some(0));
    assert_eq!(bare_sink.stdout_string(), "0|1");

    let abs_req = ExecRequest {
        exp_id: ExperimentId::new("exp_abs_cmd")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: "exp_sub".to_owned(),
        command: vec![abs_script.to_string_lossy().into_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };
    let abs_sink = Arc::new(RecordingSink::default());
    let abs_outcome =
        rt.block_on(executor.execute(&abs_req, CancelToken::new(), abs_sink.clone()))?;
    assert_eq!(abs_outcome.termination, ExecTermination::Completed);
    assert_eq!(abs_outcome.exit_code, Some(0));
    let stdout = abs_sink.stdout_string();
    assert!(stdout.contains("REL_OK|0|1|1|utf-8"), "stdout={stdout:?}");
    assert!(stdout.contains("MARKER_PRESENT"), "stdout={stdout:?}");
    Ok(())
}

#[test]
fn local_executor_relative_missing_parent_returns_execution_failure_with_original_program_name()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("missing_parent")?;
    let exp_sub = workspace.path().join("exp_sub");
    std::fs::create_dir_all(&exp_sub)?;

    let req = ExecRequest {
        exp_id: ExperimentId::new("exp_missing_parent")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: "exp_sub".to_owned(),
        command: vec!["./missing_dir/no_such_tool".to_owned()],
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 15,
    };

    let executor = LocalExecutor::new();
    let sink: Arc<dyn LogStreamSink> = Arc::new(RecordingSink::default());
    let err = rt
        .block_on(executor.execute(&req, CancelToken::new(), sink))
        .err()
        .ok_or("expected spawn failure for missing relative executable")?;
    assert_eq!(err.code(), ErrorCode::ExecutionFailure);
    assert!(
        err.to_string()
            .contains("failed to spawn command './missing_dir/no_such_tool'"),
        "err={err}"
    );
    Ok(())
}

#[test]
fn local_executor_defaults_debian_frontend_noninteractive_and_honors_overrides()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let workspace = TempDirGuard::new("debian_frontend_env")?;
    let executor = LocalExecutor::new();
    let command = build_read_two_env_vars_command("DEBIAN_FRONTEND", "GIT_TERMINAL_PROMPT");

    let default_req = ExecRequest {
        exp_id: ExperimentId::new("exp_debian_default")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: command.clone(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };
    let default_sink = Arc::new(RecordingSink::default());
    let default_outcome =
        rt.block_on(executor.execute(&default_req, CancelToken::new(), default_sink.clone()))?;
    assert_eq!(default_outcome.termination, ExecTermination::Completed);
    assert_eq!(default_outcome.exit_code, Some(0));
    assert_eq!(default_sink.stdout_string(), "noninteractive|0");

    let mut override_env = BTreeMap::new();
    override_env.insert("DEBIAN_FRONTEND".to_owned(), "readline".to_owned());
    let override_req = ExecRequest {
        exp_id: ExperimentId::new("exp_debian_override")?,
        workspace_root: workspace.path().to_path_buf(),
        cwd_rel: ".".to_owned(),
        command: command.clone(),
        env: override_env,
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
    };
    let override_sink = Arc::new(RecordingSink::default());
    let override_outcome =
        rt.block_on(executor.execute(&override_req, CancelToken::new(), override_sink.clone()))?;
    assert_eq!(override_outcome.termination, ExecTermination::Completed);
    assert_eq!(override_outcome.exit_code, Some(0));
    assert_eq!(override_sink.stdout_string(), "readline|0");

    #[cfg(windows)]
    {
        let mut lower_env = BTreeMap::new();
        lower_env.insert("debian_frontend".to_owned(), "readline".to_owned());
        let lower_req = ExecRequest {
            exp_id: ExperimentId::new("exp_debian_win_case")?,
            workspace_root: workspace.path().to_path_buf(),
            cwd_rel: ".".to_owned(),
            command,
            env: lower_env,
            target: ExecTargetSpec::Local,
            timeout_secs: 30,
        };
        let lower_sink = Arc::new(RecordingSink::default());
        let lower_outcome =
            rt.block_on(executor.execute(&lower_req, CancelToken::new(), lower_sink.clone()))?;
        assert_eq!(lower_outcome.termination, ExecTermination::Completed);
        assert_eq!(lower_outcome.exit_code, Some(0));
        assert_eq!(lower_sink.stdout_string(), "readline|0");
    }

    Ok(())
}

fn write_mock_gpu_probe_script(
    dir: &Path,
    stem: &str,
    stdout_payload: &[u8],
    stderr_payload: &[u8],
    exit_code: i32,
    args_file: Option<&Path>,
) -> Result<ProbeCommand, Box<dyn Error>> {
    let out_file = dir.join(format!("{stem}.out.txt"));
    let err_file = dir.join(format!("{stem}.err.txt"));
    std::fs::write(&out_file, stdout_payload)?;
    std::fs::write(&err_file, stderr_payload)?;

    #[cfg(unix)]
    {
        let script_path = dir.join(format!("{stem}.sh"));
        let mut body = String::from("#!/bin/sh\n");
        if let Some(args_target) = args_file {
            let quoted_args = posix_shell_quote(&args_target.to_string_lossy())?;
            body.push_str(&format!("printf '%s' \"$*\" > {quoted_args}\n"));
        }
        if !stderr_payload.is_empty() {
            let quoted_err = posix_shell_quote(&err_file.to_string_lossy())?;
            if exit_code == 0 {
                body.push_str(&format!("cat {quoted_err} >&2 || exit 77\n"));
            } else {
                body.push_str(&format!("cat {quoted_err} >&2\n"));
            }
        }
        if !stdout_payload.is_empty() {
            let quoted_out = posix_shell_quote(&out_file.to_string_lossy())?;
            body.push_str(&format!("cat {quoted_out}\n"));
        }
        body.push_str(&format!("exit {exit_code}\n"));
        std::fs::write(&script_path, body)?;
        Ok(ProbeCommand::with_prefix_args(
            "/bin/sh",
            [script_path.as_os_str()],
        ))
    }

    #[cfg(windows)]
    {
        let script_path = dir.join(format!("{stem}.cmd"));
        let mut lines = vec!["@echo off".to_owned()];
        if let Some(args_target) = args_file {
            lines.push(format!("echo %*>\"{}\"", args_target.display()));
        }
        if !stderr_payload.is_empty() {
            if exit_code == 0 {
                lines.push(format!(
                    "type \"{}\" 1>&2 || exit /b 77",
                    err_file.display()
                ));
            } else {
                lines.push(format!("type \"{}\" 1>&2", err_file.display()));
            }
        }
        if !stdout_payload.is_empty() {
            lines.push(format!("type \"{}\"", out_file.display()));
        }
        lines.push(format!("exit /b {exit_code}"));
        let body = format!("{}\r\n", lines.join("\r\n"));
        std::fs::write(&script_path, body)?;
        Ok(ProbeCommand::with_prefix_args(
            "cmd",
            [
                OsStr::new("/D"),
                OsStr::new("/C"),
                OsStr::new("call"),
                script_path.as_os_str(),
            ],
        ))
    }
}

fn write_hanging_gpu_probe_script(dir: &Path, stem: &str) -> Result<ProbeCommand, Box<dyn Error>> {
    #[cfg(unix)]
    {
        let script_path = dir.join(format!("{stem}.sh"));
        std::fs::write(&script_path, "#!/bin/sh\nexec sleep 10\n")?;
        Ok(ProbeCommand::with_prefix_args(
            "/bin/sh",
            [script_path.as_os_str()],
        ))
    }

    #[cfg(windows)]
    {
        let script_path = dir.join(format!("{stem}.cmd"));
        std::fs::write(
            &script_path,
            "@echo off\r\nping -n 10 127.0.0.1 >nul 2>nul\r\nexit /b 0\r\n",
        )?;
        Ok(ProbeCommand::with_prefix_args(
            "cmd",
            [
                OsStr::new("/D"),
                OsStr::new("/C"),
                OsStr::new("call"),
                script_path.as_os_str(),
            ],
        ))
    }
}

#[test]
fn command_gpu_probe_nvidia_smi_success_returns_sorted_devices_and_forwards_args()
-> Result<(), Box<dyn Error>> {
    let temp = TempDirGuard::new("gpu_probe_nvidia_ok")?;
    let args_file = temp.path().join("nvidia_args.txt");
    let csv = concat!(
        "1, GPU-1111, NVIDIA GeForce RTX 2080 Ti, 11264, 2048, 33, 61\n",
        "0, GPU-0000, NVIDIA A100-SXM4-80GB, PCIe Gen4, 81920, 4096, [N/A], 42\n",
    );
    let nvidia_cmd = write_mock_gpu_probe_script(
        temp.path(),
        "mock_nvidia",
        csv.as_bytes(),
        b"",
        0,
        Some(&args_file),
    )?;
    let missing_rocm = ProbeCommand::new(temp.path().join("no_such_rocm_probe_bin"));

    let probe: Box<dyn GpuProbe> = Box::new(CommandGpuProbe::with_commands(
        nvidia_cmd,
        missing_rocm,
        Duration::from_secs(5),
    ));
    let inventory = probe.probe()?;

    assert_eq!(inventory.source, NVIDIA_SMI_SOURCE);
    assert_eq!(inventory.probe_error, None);
    assert_eq!(
        inventory.devices,
        vec![
            GpuDevice {
                index: 0,
                uuid: "GPU-0000".to_owned(),
                name: "NVIDIA A100-SXM4-80GB, PCIe Gen4".to_owned(),
                vram_total_mb: 81920,
                vram_free_mb: 77824,
                utilization_pct: None,
                temperature_c: Some(42),
            },
            GpuDevice {
                index: 1,
                uuid: "GPU-1111".to_owned(),
                name: "NVIDIA GeForce RTX 2080 Ti".to_owned(),
                vram_total_mb: 11264,
                vram_free_mb: 9216,
                utilization_pct: Some(33),
                temperature_c: Some(61),
            },
        ]
    );

    let captured_args = std::fs::read_to_string(&args_file)?;
    for expected_arg in NVIDIA_SMI_QUERY_ARGS {
        assert!(
            captured_args.contains(expected_arg),
            "captured_args={captured_args:?} missing {expected_arg:?}"
        );
    }
    Ok(())
}

#[test]
fn command_gpu_probe_falls_back_to_rocm_smi_when_nvidia_exits_nonzero() -> Result<(), Box<dyn Error>>
{
    let temp = TempDirGuard::new("gpu_probe_rocm_fallback")?;
    let rocm_args_file = temp.path().join("rocm_args.txt");
    let nvidia_cmd = write_mock_gpu_probe_script(
        temp.path(),
        "mock_nvidia_fail",
        b"",
        b"NVIDIA-SMI has failed because it could not communicate with the NVIDIA driver.\n",
        9,
        None,
    )?;
    let rocm_csv = concat!(
        "device,GPU ID,Unique ID,VRAM Total Memory (B),VRAM Total Used Memory (B)\n",
        "card1,0x740c,0xfeedfacecafebeef,68719476736,4294967296\n",
        "card0,0x740c,N/A,68719476736,1073741824\n",
    );
    let rocm_cmd = write_mock_gpu_probe_script(
        temp.path(),
        "mock_rocm_ok",
        rocm_csv.as_bytes(),
        b"",
        0,
        Some(&rocm_args_file),
    )?;

    let probe = CommandGpuProbe::with_commands(nvidia_cmd, rocm_cmd, Duration::from_secs(5));
    let inventory = probe.probe()?;

    assert_eq!(inventory.source, ROCM_SMI_SOURCE);
    assert_eq!(inventory.probe_error, None);
    assert_eq!(
        inventory.devices,
        vec![
            GpuDevice {
                index: 0,
                uuid: "rocm-0".to_owned(),
                name: "0x740c".to_owned(),
                vram_total_mb: 65536,
                vram_free_mb: 64512,
                utilization_pct: None,
                temperature_c: None,
            },
            GpuDevice {
                index: 1,
                uuid: "0xfeedfacecafebeef".to_owned(),
                name: "0x740c".to_owned(),
                vram_total_mb: 65536,
                vram_free_mb: 61440,
                utilization_pct: None,
                temperature_c: None,
            },
        ]
    );

    let captured_args = std::fs::read_to_string(&rocm_args_file)?;
    for expected_arg in ROCM_SMI_QUERY_ARGS {
        assert!(
            captured_args.contains(expected_arg),
            "captured_args={captured_args:?} missing {expected_arg:?}"
        );
    }
    Ok(())
}

#[test]
fn command_gpu_probe_degrades_gracefully_when_both_probes_missing_or_failing()
-> Result<(), Box<dyn Error>> {
    let temp = TempDirGuard::new("gpu_probe_both_missing")?;
    let missing_nvidia = ProbeCommand::new(temp.path().join("missing_nvidia_probe"));
    let missing_rocm = ProbeCommand::new(temp.path().join("missing_rocm_probe"));

    let missing_probe =
        CommandGpuProbe::with_commands(missing_nvidia, missing_rocm, Duration::from_secs(3));
    let missing_inv = missing_probe.probe()?;
    assert!(missing_inv.devices.is_empty());
    assert_eq!(missing_inv.source, NO_GPU_SOURCE);
    let missing_err = missing_inv
        .probe_error
        .ok_or("expected probe_error when both tools are missing")?;
    assert!(missing_err.len() <= MAX_REASON_LEN);
    assert!(
        missing_err.contains(NVIDIA_SMI_SOURCE) && missing_err.contains(ROCM_SMI_SOURCE),
        "missing_err={missing_err:?}"
    );

    let garbage_nvidia = write_mock_gpu_probe_script(
        temp.path(),
        "mock_nvidia_garbage",
        b"driver error: unexpected non-csv banner\n",
        b"",
        0,
        None,
    )?;
    let failing_rocm = write_mock_gpu_probe_script(
        temp.path(),
        "mock_rocm_fail",
        b"",
        &vec![b'E'; 16 * 1024],
        1,
        None,
    )?;
    let failing_probe =
        CommandGpuProbe::with_commands(garbage_nvidia, failing_rocm, Duration::from_secs(5));
    let failing_inv = failing_probe.probe()?;
    assert!(failing_inv.devices.is_empty());
    assert_eq!(failing_inv.source, NO_GPU_SOURCE);
    let failing_err = failing_inv
        .probe_error
        .ok_or("expected probe_error when both tools fail")?;
    assert!(failing_err.len() <= MAX_REASON_LEN);
    Ok(())
}

#[test]
fn command_gpu_probe_kills_hanging_mock_at_short_timeout_and_can_fallback()
-> Result<(), Box<dyn Error>> {
    let temp = TempDirGuard::new("gpu_probe_hang")?;
    let hang_nvidia = write_hanging_gpu_probe_script(temp.path(), "mock_nvidia_hang")?;
    let missing_rocm = ProbeCommand::new(temp.path().join("missing_rocm_after_hang"));

    let probe = CommandGpuProbe::with_commands(
        hang_nvidia.clone(),
        missing_rocm,
        Duration::from_millis(250),
    );
    let start = Instant::now();
    let inventory = probe.probe()?;
    let elapsed = start.elapsed();

    assert!(elapsed < Duration::from_secs(4), "elapsed={elapsed:?}");
    assert!(inventory.devices.is_empty());
    assert_eq!(inventory.source, NO_GPU_SOURCE);
    let err = inventory
        .probe_error
        .ok_or("expected timeout probe_error for hanging mock")?;
    assert!(err.contains("timed out"), "err={err:?}");

    let rocm_csv = concat!(
        "device,GPU ID,Unique ID,VRAM Total Memory (B),VRAM Total Used Memory (B)\n",
        "card0,0x740c,0xabcd1234,34359738368,2147483648\n",
    );
    let ok_rocm = write_mock_gpu_probe_script(
        temp.path(),
        "mock_rocm_after_timeout",
        rocm_csv.as_bytes(),
        b"",
        0,
        None,
    )?;
    let fallback_probe =
        CommandGpuProbe::with_commands(hang_nvidia, ok_rocm, Duration::from_millis(1_500));
    let fallback_start = Instant::now();
    let fallback_inv = fallback_probe.probe()?;
    let fallback_elapsed = fallback_start.elapsed();

    assert!(
        fallback_elapsed < Duration::from_secs(6),
        "fallback_elapsed={fallback_elapsed:?} inv={fallback_inv:?}"
    );
    assert_eq!(
        fallback_inv.source, ROCM_SMI_SOURCE,
        "fallback_inv={fallback_inv:?}"
    );
    assert_eq!(fallback_inv.probe_error, None);
    assert_eq!(fallback_inv.devices.len(), 1);
    assert_eq!(fallback_inv.devices[0].uuid, "0xabcd1234");
    Ok(())
}

#[test]
fn command_gpu_probe_bounds_noisy_stdout_over_64kib_and_chatty_stderr() -> Result<(), Box<dyn Error>>
{
    let temp = TempDirGuard::new("gpu_probe_noisy")?;
    let mut noisy_stdout = Vec::with_capacity(MAX_GPU_PROBE_BYTES * 2);
    let sample_line = b"0, GPU-noisy-0000, NVIDIA GeForce RTX 2080 Ti, 11264, 1024, 12, 45\n";
    while noisy_stdout.len() < MAX_GPU_PROBE_BYTES * 2 {
        noisy_stdout.extend_from_slice(sample_line);
    }

    let noisy_nvidia = write_mock_gpu_probe_script(
        temp.path(),
        "mock_nvidia_noisy",
        &noisy_stdout,
        b"",
        0,
        None,
    )?;
    let missing_rocm = ProbeCommand::new(temp.path().join("missing_rocm_noisy"));

    let noisy_probe =
        CommandGpuProbe::with_commands(noisy_nvidia, missing_rocm, Duration::from_secs(5));
    let start = Instant::now();
    let noisy_inv = noisy_probe.probe()?;
    let elapsed = start.elapsed();

    assert!(elapsed < Duration::from_secs(5), "elapsed={elapsed:?}");
    assert!(noisy_inv.devices.is_empty());
    assert_eq!(noisy_inv.source, NO_GPU_SOURCE);
    let err = noisy_inv
        .probe_error
        .ok_or("expected stdout size limit error")?;
    assert!(
        err.contains("exceeded") && err.contains(&MAX_GPU_PROBE_BYTES.to_string()),
        "err={err:?}"
    );

    let stderr_line = b"WARNING: driver init notice 00000000000000000000000000000000000\n";
    let mut chatty_stderr = Vec::with_capacity(81_920);
    while chatty_stderr.len() < 81_920 {
        chatty_stderr.extend_from_slice(stderr_line);
    }
    chatty_stderr.truncate(81_920);
    assert_eq!(chatty_stderr.len(), 81_920);

    let valid_stdout = b"0, GPU-chatty, NVIDIA RTX 3090, 24576, 4096, 20, 55\n";
    let chatty_nvidia = write_mock_gpu_probe_script(
        temp.path(),
        "mock_nvidia_chatty_stderr",
        valid_stdout,
        &chatty_stderr,
        0,
        None,
    )?;
    let missing_rocm_2 = ProbeCommand::new(temp.path().join("missing_rocm_chatty"));
    let chatty_probe =
        CommandGpuProbe::with_commands(chatty_nvidia, missing_rocm_2, Duration::from_secs(5));
    let chatty_inv = chatty_probe.probe()?;
    assert_eq!(
        chatty_inv.source, NVIDIA_SMI_SOURCE,
        "chatty_inv={chatty_inv:?}"
    );
    assert_eq!(chatty_inv.probe_error, None);
    assert_eq!(chatty_inv.devices.len(), 1);
    assert_eq!(chatty_inv.devices[0].uuid, "GPU-chatty");
    assert_eq!(chatty_inv.devices[0].vram_free_mb, 20480);
    Ok(())
}

#[test]
fn command_gpu_probe_strips_control_chars_from_probe_error() -> Result<(), Box<dyn Error>> {
    let temp = TempDirGuard::new("gpu_probe_ctrl_chars")?;
    let dirty_nvidia = write_mock_gpu_probe_script(
        temp.path(),
        "mock_nvidia_ctrl",
        b"",
        b"\x1b[31mERROR\x00bad\x07\x7f\n",
        1,
        None,
    )?;
    let missing_rocm = ProbeCommand::new(temp.path().join("missing_rocm_ctrl"));

    let probe = CommandGpuProbe::with_commands(dirty_nvidia, missing_rocm, Duration::from_secs(5));
    let inv = probe.probe()?;
    assert!(inv.devices.is_empty());
    assert_eq!(inv.source, NO_GPU_SOURCE);
    let err = inv
        .probe_error
        .ok_or("expected probe_error for failing mock with control chars")?;
    assert!(!err.chars().any(char::is_control), "err={err:?}");
    assert!(err.contains("ERROR"), "err={err:?}");
    assert!(err.contains("bad"), "err={err:?}");
    assert!(err.len() <= MAX_REASON_LEN);
    Ok(())
}
