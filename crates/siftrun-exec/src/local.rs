use std::collections::BTreeMap;
use std::future::{Future, poll_fn};
use std::pin::{Pin, pin};
use std::process::Stdio;
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use siftrun_core::{
    CancelToken, CommandExecutor, CoreError, ExecOutcome, ExecRequest, ExecTargetKind,
    ExecTargetSpec, ExecTermination, LogStream, LogStreamSink, validate_env_map,
    validate_timeout_secs,
};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use crate::path_guard::{
    resolve_local_program, resolve_workspace_cwd, strip_windows_verbatim_prefix,
};

pub const STREAM_READ_BUFFER_BYTES: usize = 65_536;
pub(crate) const DEFAULT_STREAM_ENV: [(&str, &str); 5] = [
    ("DEBIAN_FRONTEND", "noninteractive"),
    ("GIT_TERMINAL_PROMPT", "0"),
    ("PIP_NO_INPUT", "1"),
    ("PYTHONIOENCODING", "utf-8"),
    ("PYTHONUNBUFFERED", "1"),
];
const COMPLETED_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
const ABORTED_DRAIN_TIMEOUT: Duration = Duration::from_millis(250);
const CHILD_REAP_TIMEOUT: Duration = Duration::from_secs(2);

#[cfg(any(unix, windows))]
const TREE_HELPER_TIMEOUT: Duration = Duration::from_secs(5);
#[cfg(any(unix, windows))]
const DROP_POLL_INTERVAL: Duration = Duration::from_millis(10);

#[cfg(unix)]
const UNIX_TERM_GRACE_TIMEOUT: Duration = Duration::from_millis(150);
#[cfg(unix)]
const DROP_CLEANUP_TIMEOUT: Duration = Duration::from_millis(250);

#[cfg(windows)]
const WINDOWS_CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
const DROP_CLEANUP_TIMEOUT: Duration = Duration::from_millis(1000);

#[derive(Debug, Clone, Copy, Default)]
pub struct LocalExecutor;

impl LocalExecutor {
    pub const fn new() -> Self {
        Self
    }
}

pub(crate) struct CancelWatch {
    rx: oneshot::Receiver<()>,
    task: JoinHandle<()>,
}

impl CancelWatch {
    pub(crate) fn new(cancel: CancelToken) -> Self {
        let (tx, rx) = oneshot::channel();
        let task = tokio::spawn(async move {
            cancel.cancelled().await;
            let _ = tx.send(());
        });
        Self { rx, task }
    }

    pub(crate) fn poll_cancelled(&mut self, cx: &mut std::task::Context<'_>) -> Poll<()> {
        match Pin::new(&mut self.rx).poll(cx) {
            Poll::Ready(_) => Poll::Ready(()),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for CancelWatch {
    fn drop(&mut self) {
        self.task.abort();
    }
}

enum LocalWaitRace {
    Exited(std::io::Result<std::process::ExitStatus>),
    Cancelled,
    TimedOut,
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

pub fn describe_crash_exit_code(code: i32) -> Option<&'static str> {
    match code {
        134 => Some("SIGABRT"),
        136 => Some("SIGFPE"),
        137 => Some("SIGKILL (likely OOM killer)"),
        139 => Some("SIGSEGV (segmentation fault)"),
        143 => Some("SIGTERM"),
        -1073741819 => Some("STATUS_ACCESS_VIOLATION"),
        -1073741571 => Some("STATUS_STACK_OVERFLOW"),
        -1073740791 => Some("STATUS_STACK_BUFFER_OVERRUN"),
        _ => None,
    }
}

fn extract_exit_code_and_signal(status: std::process::ExitStatus) -> (Option<i32>, Option<i32>) {
    if let Some(code) = status.code() {
        return (Some(code), None);
    }
    #[cfg(unix)]
    if let Some(sig) = std::os::unix::process::ExitStatusExt::signal(&status) {
        return (Some(128i32.saturating_add(sig)), Some(sig));
    }
    (None, None)
}

pub fn format_signal_termination_line(signal: i32, exit_code: i32) -> String {
    match describe_crash_exit_code(exit_code) {
        Some(desc) => format!(
            "[siftrun] terminated_by_signal: signal {signal}, exit_code {exit_code} ({desc})\n"
        ),
        None => format!("[siftrun] terminated_by_signal: signal {signal}, exit_code {exit_code}\n"),
    }
}

fn validate_local_request(request: &ExecRequest) -> Result<(), CoreError> {
    if request.target != ExecTargetSpec::Local {
        return Err(CoreError::InvalidInput(
            "LocalExecutor only accepts local execution targets".to_owned(),
        ));
    }
    if request.command.is_empty() || request.command[0].trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "command must contain a non-empty executable".to_owned(),
        ));
    }
    if request.command.iter().any(|arg| arg.contains('\0')) {
        return Err(CoreError::InvalidInput(
            "command arguments must not contain NUL bytes".to_owned(),
        ));
    }
    validate_timeout_secs(request.timeout_secs)?;
    validate_env_map(&request.env)?;
    Ok(())
}

fn spawn_stream_pump<R>(
    mut reader: R,
    stream: LogStream,
    sink: Arc<dyn LogStreamSink>,
) -> JoinHandle<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut buf = vec![0u8; STREAM_READ_BUFFER_BYTES];
        loop {
            match reader.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => sink.on_chunk(stream, &buf[..n]),
            }
        }
    })
}

struct StreamPumpTask {
    handle: Option<JoinHandle<()>>,
}

impl StreamPumpTask {
    fn new(handle: Option<JoinHandle<()>>) -> Self {
        Self { handle }
    }

    async fn drain(mut self, limit: Duration) {
        let Some(mut handle) = self.handle.take() else {
            return;
        };
        if tokio::time::timeout(limit, &mut handle).await.is_err() {
            handle.abort();
            let _ = handle.await;
        }
    }
}

impl Drop for StreamPumpTask {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

struct ChildTreeGuard {
    pid: Option<u32>,
    child: Child,
    disarmed: bool,
}

impl ChildTreeGuard {
    fn new(child: Child) -> Self {
        let pid = child.id();
        Self {
            pid,
            child,
            disarmed: false,
        }
    }

    fn os_pid(&self) -> Option<u32> {
        self.child.id().or(self.pid)
    }

    fn child_mut(&mut self) -> &mut Child {
        &mut self.child
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for ChildTreeGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        if let Some(pid) = self.child.id().or(self.pid).filter(|&p| p > 0) {
            terminate_process_tree_sync_bounded(pid);
        }
    }
}

#[cfg(unix)]
fn configure_process_tree(cmd: &mut Command) {
    cmd.process_group(0);
}

#[cfg(not(unix))]
fn configure_process_tree(_cmd: &mut Command) {}

#[cfg(any(unix, windows))]
async fn run_helper_command(program: &str, args: &[&str], timeout: Duration) -> bool {
    let mut cmd = Command::new(program);
    cmd.args(args);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::null());
    cmd.stderr(Stdio::null());
    cmd.kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(WINDOWS_CREATE_NO_WINDOW);

    let Ok(mut helper) = cmd.spawn() else {
        return false;
    };

    match tokio::time::timeout(timeout, helper.wait()).await {
        Ok(Ok(status)) => status.success(),
        Ok(Err(_)) => false,
        Err(_) => {
            let _ = helper.kill().await;
            let _ = tokio::time::timeout(CHILD_REAP_TIMEOUT, helper.wait()).await;
            false
        }
    }
}

#[cfg(any(unix, windows))]
fn run_sync_helper_bounded(program: &str, args: &[&str], timeout: Duration) -> bool {
    #[cfg(windows)]
    use std::os::windows::process::CommandExt as _;

    let mut cmd = std::process::Command::new(program);
    cmd.args(args);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::null());
    cmd.stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(WINDOWS_CREATE_NO_WINDOW);

    let Ok(mut helper) = cmd.spawn() else {
        return false;
    };

    let deadline = Instant::now() + timeout;
    loop {
        match helper.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = helper.kill();
                    let _ = helper.try_wait();
                    return false;
                }
                std::thread::sleep(DROP_POLL_INTERVAL);
            }
            Err(_) => {
                let _ = helper.kill();
                let _ = helper.try_wait();
                return false;
            }
        }
    }
}

#[cfg(unix)]
async fn signal_process_group_async(signal: &str, pgid: u32) {
    let target = format!("-{pgid}");
    if !run_helper_command("kill", &[signal, "--", &target], TREE_HELPER_TIMEOUT).await {
        let _ = run_helper_command("kill", &[signal, &target], TREE_HELPER_TIMEOUT).await;
    }
}

#[cfg(unix)]
fn signal_process_group_sync(signal: &str, pgid: u32) {
    let target = format!("-{pgid}");
    if !run_sync_helper_bounded("kill", &[signal, "--", &target], DROP_CLEANUP_TIMEOUT) {
        let _ = run_sync_helper_bounded("kill", &[signal, &target], DROP_CLEANUP_TIMEOUT);
    }
}

async fn terminate_process_tree(child: &mut Child, fallback_pid: Option<u32>) {
    let target_pid = child.id().or(fallback_pid).filter(|&pid| pid > 0);

    #[cfg(unix)]
    if let Some(pgid) = target_pid {
        signal_process_group_async("-TERM", pgid).await;
        tokio::time::sleep(UNIX_TERM_GRACE_TIMEOUT).await;
        signal_process_group_async("-KILL", pgid).await;
    }

    #[cfg(windows)]
    if let Some(pid) = target_pid {
        let pid_arg = pid.to_string();
        let _ = run_helper_command(
            "taskkill",
            &["/PID", &pid_arg, "/T", "/F"],
            TREE_HELPER_TIMEOUT,
        )
        .await;
    }

    #[cfg(not(any(unix, windows)))]
    let _ = target_pid;

    let _ = child.kill().await;
    let _ = tokio::time::timeout(CHILD_REAP_TIMEOUT, child.wait()).await;
}

fn terminate_process_tree_sync_bounded(pid: u32) {
    #[cfg(unix)]
    {
        signal_process_group_sync("-KILL", pid);
    }

    #[cfg(windows)]
    {
        let pid_arg = pid.to_string();
        let _ = run_sync_helper_bounded(
            "taskkill",
            &["/PID", &pid_arg, "/T", "/F"],
            DROP_CLEANUP_TIMEOUT,
        );
    }

    #[cfg(not(any(unix, windows)))]
    let _ = pid;
}

async fn wait_child_or_abort(
    child: &mut Child,
    cancel_watch: &mut CancelWatch,
    timeout_dur: Duration,
) -> LocalWaitRace {
    let mut wait_fut = pin!(child.wait());
    let mut sleep_fut = pin!(tokio::time::sleep(timeout_dur));

    poll_fn(|cx| {
        if let Poll::Ready(result) = wait_fut.as_mut().poll(cx) {
            return Poll::Ready(LocalWaitRace::Exited(result));
        }
        if cancel_watch.poll_cancelled(cx).is_ready() {
            return Poll::Ready(LocalWaitRace::Cancelled);
        }
        if sleep_fut.as_mut().poll(cx).is_ready() {
            return Poll::Ready(LocalWaitRace::TimedOut);
        }
        Poll::Pending
    })
    .await
}

fn env_has_key(env: &BTreeMap<String, String>, target: &str) -> bool {
    #[cfg(windows)]
    {
        env.keys()
            .any(|existing| existing.eq_ignore_ascii_case(target))
    }
    #[cfg(not(windows))]
    {
        env.contains_key(target)
    }
}

fn apply_default_and_request_env(cmd: &mut Command, request_env: &BTreeMap<String, String>) {
    for (key, value) in DEFAULT_STREAM_ENV {
        if !env_has_key(request_env, key) {
            cmd.env(key, value);
        }
    }
    for (key, value) in request_env {
        cmd.env(key, value);
    }
}

async fn execute_local(
    request: &ExecRequest,
    cancel: CancelToken,
    sink: Arc<dyn LogStreamSink>,
) -> Result<ExecOutcome, CoreError> {
    validate_local_request(request)?;
    let cwd = resolve_workspace_cwd(&request.workspace_root, &request.cwd_rel)?;
    let resolved_program =
        resolve_local_program(&request.workspace_root, &cwd, &request.command[0])?;

    if cancel.is_cancelled() {
        return Ok(ExecOutcome {
            exit_code: None,
            os_pid: None,
            termination: ExecTermination::Cancelled,
            duration_ms: 0,
        });
    }

    let spawn_cwd = strip_windows_verbatim_prefix(&cwd);
    let mut cmd = Command::new(&resolved_program);
    cmd.args(&request.command[1..]);
    cmd.current_dir(&spawn_cwd);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    cmd.kill_on_drop(true);
    configure_process_tree(&mut cmd);
    apply_default_and_request_env(&mut cmd, &request.env);

    let start = Instant::now();
    let child = cmd.spawn().map_err(|err| {
        CoreError::ExecutionFailure(format!(
            "failed to spawn command '{}': {err}",
            request.command[0]
        ))
    })?;

    let mut child_guard = ChildTreeGuard::new(child);
    let os_pid = child_guard.os_pid();
    if let Some(pid) = os_pid {
        sink.on_pid(pid);
    }

    let stdout_task = StreamPumpTask::new(
        child_guard
            .child_mut()
            .stdout
            .take()
            .map(|reader| spawn_stream_pump(reader, LogStream::Stdout, Arc::clone(&sink))),
    );
    let stderr_task = StreamPumpTask::new(
        child_guard
            .child_mut()
            .stderr
            .take()
            .map(|reader| spawn_stream_pump(reader, LogStream::Stderr, Arc::clone(&sink))),
    );

    let mut cancel_watch = CancelWatch::new(cancel);
    let timeout_dur = Duration::from_secs(request.timeout_secs);
    let outcome =
        wait_child_or_abort(child_guard.child_mut(), &mut cancel_watch, timeout_dur).await;

    match outcome {
        LocalWaitRace::Exited(Ok(status)) => {
            child_guard.disarm();
            drop(child_guard);
            let (exit_code, term_signal) = extract_exit_code_and_signal(status);
            stdout_task.drain(COMPLETED_DRAIN_TIMEOUT).await;
            stderr_task.drain(COMPLETED_DRAIN_TIMEOUT).await;
            if let (Some(sig), Some(code)) = (term_signal, exit_code) {
                let line = format_signal_termination_line(sig, code);
                sink.on_chunk(LogStream::Stderr, line.as_bytes());
            }
            Ok(ExecOutcome {
                exit_code,
                os_pid,
                termination: ExecTermination::Completed,
                duration_ms: elapsed_ms(start),
            })
        }
        LocalWaitRace::Exited(Err(err)) => {
            terminate_process_tree(child_guard.child_mut(), os_pid).await;
            child_guard.disarm();
            drop(child_guard);
            stdout_task.drain(ABORTED_DRAIN_TIMEOUT).await;
            stderr_task.drain(ABORTED_DRAIN_TIMEOUT).await;
            Err(CoreError::ExecutionFailure(format!(
                "failed waiting on child process: {err}"
            )))
        }
        LocalWaitRace::Cancelled => {
            terminate_process_tree(child_guard.child_mut(), os_pid).await;
            child_guard.disarm();
            drop(child_guard);
            stdout_task.drain(ABORTED_DRAIN_TIMEOUT).await;
            stderr_task.drain(ABORTED_DRAIN_TIMEOUT).await;
            Ok(ExecOutcome {
                exit_code: None,
                os_pid,
                termination: ExecTermination::Cancelled,
                duration_ms: elapsed_ms(start),
            })
        }
        LocalWaitRace::TimedOut => {
            terminate_process_tree(child_guard.child_mut(), os_pid).await;
            child_guard.disarm();
            drop(child_guard);
            stdout_task.drain(ABORTED_DRAIN_TIMEOUT).await;
            stderr_task.drain(ABORTED_DRAIN_TIMEOUT).await;
            Ok(ExecOutcome {
                exit_code: None,
                os_pid,
                termination: ExecTermination::TimedOut,
                duration_ms: elapsed_ms(start),
            })
        }
    }
}

impl CommandExecutor for LocalExecutor {
    fn target_kind(&self) -> ExecTargetKind {
        ExecTargetKind::Local
    }

    fn execute<'a>(
        &'a self,
        request: &'a ExecRequest,
        cancel: CancelToken,
        sink: Arc<dyn LogStreamSink>,
    ) -> Pin<Box<dyn Future<Output = Result<ExecOutcome, CoreError>> + Send + 'a>> {
        Box::pin(execute_local(request, cancel, sink))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        describe_crash_exit_code, extract_exit_code_and_signal, format_signal_termination_line,
    };

    #[test]
    fn describe_crash_exit_code_maps_known_and_ignores_normal_codes() {
        assert_eq!(describe_crash_exit_code(134), Some("SIGABRT"));
        assert_eq!(describe_crash_exit_code(136), Some("SIGFPE"));
        assert_eq!(
            describe_crash_exit_code(137),
            Some("SIGKILL (likely OOM killer)")
        );
        assert_eq!(
            describe_crash_exit_code(139),
            Some("SIGSEGV (segmentation fault)")
        );
        assert_eq!(describe_crash_exit_code(143), Some("SIGTERM"));
        assert_eq!(
            describe_crash_exit_code(-1073741819),
            Some("STATUS_ACCESS_VIOLATION")
        );
        assert_eq!(
            describe_crash_exit_code(-1073741571),
            Some("STATUS_STACK_OVERFLOW")
        );
        assert_eq!(
            describe_crash_exit_code(-1073740791),
            Some("STATUS_STACK_BUFFER_OVERRUN")
        );

        for normal in [0, 1, 2, 127, -1, 138] {
            assert_eq!(describe_crash_exit_code(normal), None);
        }
    }

    #[test]
    fn format_signal_termination_line_formats_known_and_unknown_signals() {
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

    #[cfg(windows)]
    #[test]
    fn extract_exit_code_and_signal_preserves_windows_exit_codes() {
        use std::os::windows::process::ExitStatusExt as _;

        let status_137 = std::process::ExitStatus::from_raw(137);
        assert_eq!(extract_exit_code_and_signal(status_137), (Some(137), None));

        let status_av = std::process::ExitStatus::from_raw(0xC000_0005);
        assert_eq!(
            extract_exit_code_and_signal(status_av),
            (Some(-1073741819), None)
        );
    }

    #[cfg(unix)]
    #[test]
    fn extract_exit_code_and_signal_maps_unix_signals_and_normal_exits() {
        use std::os::unix::process::ExitStatusExt as _;

        let status_sigkill = std::process::ExitStatus::from_raw(9);
        assert_eq!(
            extract_exit_code_and_signal(status_sigkill),
            (Some(137), Some(9))
        );

        let status_normal_137 = std::process::ExitStatus::from_raw(137 << 8);
        assert_eq!(
            extract_exit_code_and_signal(status_normal_137),
            (Some(137), None)
        );
    }
}
