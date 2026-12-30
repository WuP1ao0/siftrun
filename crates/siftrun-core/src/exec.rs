use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use crate::error::CoreError;
use crate::ids::ExperimentId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecTargetKind {
    Local,
    Ssh,
}

impl ExecTargetKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Ssh => "ssh",
        }
    }
}

impl fmt::Display for ExecTargetKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ExecTargetKind {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "local" => Ok(Self::Local),
            "ssh" => Ok(Self::Ssh),
            other => Err(CoreError::InvalidInput(format!(
                "unknown exec target kind: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExecTargetSpec {
    Local,
    Ssh { profile: String },
}

impl ExecTargetSpec {
    pub const fn kind(&self) -> ExecTargetKind {
        match self {
            Self::Local => ExecTargetKind::Local,
            Self::Ssh { .. } => ExecTargetKind::Ssh,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogStream {
    Stdout,
    Stderr,
}

impl LogStream {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stdout => "stdout",
            Self::Stderr => "stderr",
        }
    }
}

impl fmt::Display for LogStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LogStream {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "stdout" => Ok(Self::Stdout),
            "stderr" => Ok(Self::Stderr),
            other => Err(CoreError::InvalidInput(format!(
                "unknown log stream: {other}"
            ))),
        }
    }
}

pub trait LogStreamSink: Send + Sync {
    fn on_chunk(&self, stream: LogStream, bytes: &[u8]);

    fn on_pid(&self, _pid: u32) {}
}

#[derive(Debug, Default)]
struct CancelState {
    cancelled: bool,
    wakers: Vec<Waker>,
}

#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    inner: Arc<Mutex<CancelState>>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        let wakers = {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if guard.cancelled {
                return;
            }
            guard.cancelled = true;
            std::mem::take(&mut guard.wakers)
        };
        for waker in wakers {
            waker.wake();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.cancelled
    }

    pub fn cancelled(&self) -> CancelFuture {
        CancelFuture {
            inner: Arc::clone(&self.inner),
        }
    }
}

#[derive(Debug)]
pub struct CancelFuture {
    inner: Arc<Mutex<CancelState>>,
}

impl Future for CancelFuture {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.cancelled {
            Poll::Ready(())
        } else {
            guard.wakers.push(cx.waker().clone());
            Poll::Pending
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExecRequest {
    pub exp_id: ExperimentId,
    pub workspace_root: PathBuf,
    pub cwd_rel: String,
    pub command: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub target: ExecTargetSpec,
    pub timeout_secs: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecTermination {
    Completed,
    Cancelled,
    TimedOut,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExecOutcome {
    pub exit_code: Option<i32>,
    pub os_pid: Option<u32>,
    pub termination: ExecTermination,
    pub duration_ms: u64,
}

pub trait CommandExecutor: Send + Sync {
    fn target_kind(&self) -> ExecTargetKind;

    fn execute<'a>(
        &'a self,
        request: &'a ExecRequest,
        cancel: CancelToken,
        sink: Arc<dyn LogStreamSink>,
    ) -> Pin<Box<dyn Future<Output = Result<ExecOutcome, CoreError>> + Send + 'a>>;
}
