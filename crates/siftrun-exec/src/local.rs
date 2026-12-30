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

use crate::path_guard::resolve_workspace_cwd;

const STREAM_READ_BUFFER_BYTES: usize = 8192;
const COMPLETED_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
const ABORTED_DRAIN_TIMEOUT: Duration = Duration::from_millis(250);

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

async fn drain_stream_task(task: Option<JoinHandle<()>>, limit: Duration) {
    let Some(mut handle) = task else {
        return;
    };
    if tokio::time::timeout(limit, &mut handle).await.is_err() {
        handle.abort();
        let _ = handle.await;
    }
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

async fn execute_local(
    request: &ExecRequest,
    cancel: CancelToken,
    sink: Arc<dyn LogStreamSink>,
) -> Result<ExecOutcome, CoreError> {
    validate_local_request(request)?;
    let cwd = resolve_workspace_cwd(&request.workspace_root, &request.cwd_rel)?;

    if cancel.is_cancelled() {
        return Ok(ExecOutcome {
            exit_code: None,
            os_pid: None,
            termination: ExecTermination::Cancelled,
            duration_ms: 0,
        });
    }

    let mut cmd = Command::new(&request.command[0]);
    cmd.args(&request.command[1..]);
    cmd.current_dir(&cwd);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    cmd.kill_on_drop(true);
    for (key, value) in &request.env {
        cmd.env(key, value);
    }

    let start = Instant::now();
    let mut child = cmd.spawn().map_err(|err| {
        CoreError::ExecutionFailure(format!(
            "failed to spawn command '{}': {err}",
            request.command[0]
        ))
    })?;

    let os_pid = child.id();
    if let Some(pid) = os_pid {
        sink.on_pid(pid);
    }

    let stdout_task = child
        .stdout
        .take()
        .map(|reader| spawn_stream_pump(reader, LogStream::Stdout, Arc::clone(&sink)));
    let stderr_task = child
        .stderr
        .take()
        .map(|reader| spawn_stream_pump(reader, LogStream::Stderr, Arc::clone(&sink)));

    let mut cancel_watch = CancelWatch::new(cancel);
    let timeout_dur = Duration::from_secs(request.timeout_secs);
    let outcome = wait_child_or_abort(&mut child, &mut cancel_watch, timeout_dur).await;

    match outcome {
        LocalWaitRace::Exited(Ok(status)) => {
            drain_stream_task(stdout_task, COMPLETED_DRAIN_TIMEOUT).await;
            drain_stream_task(stderr_task, COMPLETED_DRAIN_TIMEOUT).await;
            Ok(ExecOutcome {
                exit_code: status.code(),
                os_pid,
                termination: ExecTermination::Completed,
                duration_ms: elapsed_ms(start),
            })
        }
        LocalWaitRace::Exited(Err(err)) => {
            let _ = child.kill().await;
            drain_stream_task(stdout_task, ABORTED_DRAIN_TIMEOUT).await;
            drain_stream_task(stderr_task, ABORTED_DRAIN_TIMEOUT).await;
            Err(CoreError::ExecutionFailure(format!(
                "failed waiting on child process: {err}"
            )))
        }
        LocalWaitRace::Cancelled => {
            let _ = child.kill().await;
            drain_stream_task(stdout_task, ABORTED_DRAIN_TIMEOUT).await;
            drain_stream_task(stderr_task, ABORTED_DRAIN_TIMEOUT).await;
            Ok(ExecOutcome {
                exit_code: None,
                os_pid,
                termination: ExecTermination::Cancelled,
                duration_ms: elapsed_ms(start),
            })
        }
        LocalWaitRace::TimedOut => {
            let _ = child.kill().await;
            drain_stream_task(stdout_task, ABORTED_DRAIN_TIMEOUT).await;
            drain_stream_task(stderr_task, ABORTED_DRAIN_TIMEOUT).await;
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
