use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use crate::config::is_shell_metachar;
use crate::constants::MAX_CONTAINER_MOUNTS;
use crate::error::CoreError;
use crate::ids::{ExperimentId, validate_relative_path};

fn validate_profile_name(kind: &str, profile: &str) -> Result<(), CoreError> {
    if profile.is_empty() {
        return Err(CoreError::InvalidInput(format!(
            "{kind} profile name must not be empty"
        )));
    }
    if profile.starts_with('-') {
        return Err(CoreError::InvalidInput(format!(
            "{kind} profile name must not start with '-'"
        )));
    }
    if profile
        .chars()
        .any(|ch| ch.is_control() || ch.is_whitespace() || is_shell_metachar(ch))
    {
        return Err(CoreError::InvalidInput(format!(
            "{kind} profile name contains forbidden characters"
        )));
    }
    Ok(())
}

fn validate_container_image(image: &str) -> Result<(), CoreError> {
    if image.is_empty() {
        return Err(CoreError::InvalidInput(
            "container image must not be empty".to_owned(),
        ));
    }
    if image.starts_with('-') {
        return Err(CoreError::InvalidInput(
            "container image must not start with '-'".to_owned(),
        ));
    }
    if image
        .chars()
        .any(|ch| ch.is_control() || ch.is_whitespace() || is_shell_metachar(ch))
    {
        return Err(CoreError::InvalidInput(
            "container image contains forbidden characters".to_owned(),
        ));
    }
    if image.contains("..") {
        return Err(CoreError::PathTraversalDenied(
            "container image must not contain '..'".to_owned(),
        ));
    }
    if image.to_ascii_lowercase().contains("docker.sock") {
        return Err(CoreError::InvalidInput(
            "container image must not reference docker.sock".to_owned(),
        ));
    }
    Ok(())
}

fn validate_container_mount(mount: &str) -> Result<(), CoreError> {
    if mount.is_empty() {
        return Err(CoreError::InvalidInput(
            "container mount must not be empty".to_owned(),
        ));
    }
    if mount.starts_with('-') {
        return Err(CoreError::InvalidInput(format!(
            "container mount must not start with '-': {mount}"
        )));
    }
    if mount.starts_with('/') || mount.starts_with('\\') {
        return Err(CoreError::PathTraversalDenied(format!(
            "container mount must be a relative path: {mount}"
        )));
    }
    if mount.chars().any(|ch| {
        ch.is_control()
            || ch.is_whitespace()
            || is_shell_metachar(ch)
            || ch == ':'
            || ch == ','
            || ch == '\\'
    }) {
        return Err(CoreError::InvalidInput(format!(
            "container mount contains forbidden characters: {mount}"
        )));
    }
    for segment in mount.split('/') {
        if segment.is_empty() || segment == "." {
            return Err(CoreError::InvalidInput(format!(
                "container mount must be a canonical relative path: {mount}"
            )));
        }
        if segment == ".." {
            return Err(CoreError::PathTraversalDenied(format!(
                "container mount must not contain '..': {mount}"
            )));
        }
    }
    if mount.to_ascii_lowercase().contains("docker.sock") {
        return Err(CoreError::InvalidInput(format!(
            "container mount must not reference docker.sock: {mount}"
        )));
    }
    let normalized = validate_relative_path(mount)?;
    if normalized == "." || normalized != mount {
        return Err(CoreError::InvalidInput(format!(
            "container mount must be a canonical relative path: {mount}"
        )));
    }
    let lower_norm = normalized.to_ascii_lowercase();
    if lower_norm == "proc"
        || lower_norm.starts_with("proc/")
        || lower_norm == "sys"
        || lower_norm.starts_with("sys/")
        || lower_norm.contains("docker.sock")
    {
        return Err(CoreError::InvalidInput(format!(
            "container mount references forbidden path: {mount}"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecTargetKind {
    Local,
    Ssh,
    Slurm,
    Container,
}

impl ExecTargetKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Ssh => "ssh",
            Self::Slurm => "slurm",
            Self::Container => "container",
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
            "slurm" => Ok(Self::Slurm),
            "container" => Ok(Self::Container),
            other => Err(CoreError::InvalidInput(format!(
                "unknown exec target kind: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContainerRuntime {
    Docker,
    Apptainer,
}

impl ContainerRuntime {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Docker => "docker",
            Self::Apptainer => "apptainer",
        }
    }
}

impl fmt::Display for ContainerRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ContainerRuntime {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "docker" => Ok(Self::Docker),
            "apptainer" => Ok(Self::Apptainer),
            other => Err(CoreError::InvalidInput(format!(
                "unknown container runtime: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExecTargetSpec {
    Local,
    Ssh {
        profile: String,
    },
    Slurm {
        profile: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gpus: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        time_limit_mins: Option<u32>,
    },
    Container {
        runtime: ContainerRuntime,
        image: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        mounts: Vec<String>,
        #[serde(default)]
        allow_network: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cpus: Option<u32>,
    },
}

impl ExecTargetSpec {
    pub const fn kind(&self) -> ExecTargetKind {
        match self {
            Self::Local => ExecTargetKind::Local,
            Self::Ssh { .. } => ExecTargetKind::Ssh,
            Self::Slurm { .. } => ExecTargetKind::Slurm,
            Self::Container { .. } => ExecTargetKind::Container,
        }
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        match self {
            Self::Local => Ok(()),
            Self::Ssh { profile } => validate_profile_name("ssh", profile),
            Self::Slurm {
                profile,
                gpus,
                time_limit_mins,
            } => {
                validate_profile_name("slurm", profile)?;
                if *gpus == Some(0) {
                    return Err(CoreError::InvalidInput(
                        "slurm gpus must be greater than zero".to_owned(),
                    ));
                }
                if *time_limit_mins == Some(0) {
                    return Err(CoreError::InvalidInput(
                        "slurm time_limit_mins must be greater than zero".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::Container {
                runtime: _,
                image,
                mounts,
                allow_network: _,
                cpus,
            } => {
                validate_container_image(image)?;
                if mounts.len() > MAX_CONTAINER_MOUNTS {
                    return Err(CoreError::InvalidInput(format!(
                        "container mounts count {} exceeds limit {MAX_CONTAINER_MOUNTS}",
                        mounts.len()
                    )));
                }
                for mount in mounts {
                    validate_container_mount(mount)?;
                }
                if *cpus == Some(0) {
                    return Err(CoreError::InvalidInput(
                        "container cpus must be greater than zero".to_owned(),
                    ));
                }
                Ok(())
            }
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

#[cfg(test)]
mod tests {
    use super::{ContainerRuntime, ExecTargetKind, ExecTargetSpec};
    use crate::constants::MAX_CONTAINER_MOUNTS;
    use crate::error::ErrorCode;

    #[test]
    fn exec_target_kind_and_container_runtime_round_trip() -> Result<(), Box<dyn std::error::Error>>
    {
        for (raw, kind) in [
            ("local", ExecTargetKind::Local),
            ("ssh", ExecTargetKind::Ssh),
            ("slurm", ExecTargetKind::Slurm),
            ("container", ExecTargetKind::Container),
        ] {
            assert_eq!(kind.as_str(), raw);
            assert_eq!(kind.to_string(), raw);
            assert_eq!(raw.parse::<ExecTargetKind>()?, kind);
            assert_eq!(serde_json::to_string(&kind)?, format!("\"{raw}\""));
            assert_eq!(
                serde_json::from_str::<ExecTargetKind>(&format!("\"{raw}\""))?,
                kind
            );
        }
        assert!("kubernetes".parse::<ExecTargetKind>().is_err());

        for (raw, runtime) in [
            ("docker", ContainerRuntime::Docker),
            ("apptainer", ContainerRuntime::Apptainer),
        ] {
            assert_eq!(runtime.as_str(), raw);
            assert_eq!(runtime.to_string(), raw);
            assert_eq!(raw.parse::<ContainerRuntime>()?, runtime);
            assert_eq!(serde_json::to_string(&runtime)?, format!("\"{raw}\""));
            assert_eq!(
                serde_json::from_str::<ContainerRuntime>(&format!("\"{raw}\""))?,
                runtime
            );
        }
        assert!("podman".parse::<ContainerRuntime>().is_err());
        Ok(())
    }

    #[test]
    fn exec_target_spec_serde_and_valid_cases() -> Result<(), Box<dyn std::error::Error>> {
        let slurm = ExecTargetSpec::Slurm {
            profile: "h100_cluster".to_owned(),
            gpus: Some(2),
            time_limit_mins: Some(120),
        };
        slurm.validate()?;
        assert_eq!(slurm.kind(), ExecTargetKind::Slurm);
        let slurm_json = serde_json::to_string(&slurm)?;
        assert!(slurm_json.contains("\"kind\":\"slurm\""));
        assert_eq!(serde_json::from_str::<ExecTargetSpec>(&slurm_json)?, slurm);

        let minimal_slurm: ExecTargetSpec =
            serde_json::from_str(r#"{"kind":"slurm","profile":"a100"}"#)?;
        minimal_slurm.validate()?;
        assert_eq!(
            minimal_slurm,
            ExecTargetSpec::Slurm {
                profile: "a100".to_owned(),
                gpus: None,
                time_limit_mins: None,
            }
        );

        let container = ExecTargetSpec::Container {
            runtime: ContainerRuntime::Docker,
            image: "nvcr.io/nvidia/pytorch:24.07-py3".to_owned(),
            mounts: vec!["data/train".to_owned(), "checkpoints".to_owned()],
            allow_network: false,
            cpus: Some(8),
        };
        container.validate()?;
        assert_eq!(container.kind(), ExecTargetKind::Container);
        let container_json = serde_json::to_string(&container)?;
        assert!(container_json.contains("\"kind\":\"container\""));
        assert_eq!(
            serde_json::from_str::<ExecTargetSpec>(&container_json)?,
            container
        );

        let apptainer: ExecTargetSpec = serde_json::from_str(
            r#"{"kind":"container","runtime":"apptainer","image":"docker://ubuntu:22.04"}"#,
        )?;
        apptainer.validate()?;
        assert_eq!(
            apptainer,
            ExecTargetSpec::Container {
                runtime: ContainerRuntime::Apptainer,
                image: "docker://ubuntu:22.04".to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            }
        );

        ExecTargetSpec::Local.validate()?;
        ExecTargetSpec::Ssh {
            profile: "gpu01".to_owned(),
        }
        .validate()?;
        Ok(())
    }

    #[test]
    fn exec_target_spec_validate_rejects_adversarial_slurm_and_container_inputs() {
        for bad_profile in ["", " ", "-bad", "a b", "a;id", "a\nb", "$(whoami)"] {
            let slurm = ExecTargetSpec::Slurm {
                profile: bad_profile.to_owned(),
                gpus: Some(1),
                time_limit_mins: Some(30),
            };
            assert_eq!(
                slurm.validate().err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput),
                "expected rejection for slurm profile: {bad_profile:?}"
            );
        }

        assert_eq!(
            ExecTargetSpec::Slurm {
                profile: "h100".to_owned(),
                gpus: Some(0),
                time_limit_mins: None,
            }
            .validate()
            .err()
            .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
        assert_eq!(
            ExecTargetSpec::Slurm {
                profile: "h100".to_owned(),
                gpus: None,
                time_limit_mins: Some(0),
            }
            .validate()
            .err()
            .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        for bad_image in [
            "",
            "-v",
            "ubuntu:22.04;id",
            "ubuntu 22.04",
            "ubuntu\n22.04",
            "../evil.sif",
            "img/../../evil",
            "/var/run/docker.sock",
            "registry/Docker.Sock:latest",
        ] {
            let spec = ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: bad_image.to_owned(),
                mounts: Vec::new(),
                allow_network: false,
                cpus: None,
            };
            assert!(
                spec.validate().is_err(),
                "expected rejection for container image: {bad_image:?}"
            );
        }

        for bad_mount in [
            "",
            " ",
            " data ",
            "data foo",
            "data\tfoo",
            "-v",
            "--privileged",
            "-",
            "data;id",
            "data$(whoami)",
            "data`id`",
            "data|sh",
            "data&id",
            "data\\sub",
            "data,rw",
            "data,type=bind",
            ".",
            "./",
            "./data",
            "a/./b",
            "a/.",
            "a//b",
            "data/",
            "..",
            "../secret",
            "data/../../secret",
            "/etc/passwd",
            "\\windows\\system32",
            "data:/workspace/data",
            "C:/data",
            "run/docker.sock",
            "run/Docker.Sock",
            "/proc",
            "/proc/self",
            "/sys",
            "proc",
            "proc/1/environ",
            "PROC/cpuinfo",
            "sys",
            "sys/fs/cgroup",
            "SYS/kernel",
            "data\n/evil",
        ] {
            let spec = ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: vec![bad_mount.to_owned()],
                allow_network: false,
                cpus: None,
            };
            assert!(
                spec.validate().is_err(),
                "expected rejection for container mount: {bad_mount:?}"
            );
        }

        let too_many_mounts = ExecTargetSpec::Container {
            runtime: ContainerRuntime::Docker,
            image: "ubuntu:22.04".to_owned(),
            mounts: (0..=MAX_CONTAINER_MOUNTS)
                .map(|idx| format!("dir_{idx}"))
                .collect(),
            allow_network: false,
            cpus: Some(2),
        };
        assert_eq!(
            too_many_mounts.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let zero_cpus = ExecTargetSpec::Container {
            runtime: ContainerRuntime::Apptainer,
            image: "sif/env.sif".to_owned(),
            mounts: vec!["data".to_owned()],
            allow_network: false,
            cpus: Some(0),
        };
        assert_eq!(
            zero_cpus.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
    }

    #[test]
    fn container_mount_rejects_cli_shell_whitespace_backslash_dot_and_comma_bypasses() {
        let bypasses = [
            "-v",
            "--privileged",
            "data;id",
            "data$(whoami)",
            "data`id`",
            "data|sh",
            "data&id",
            "data foo",
            " data ",
            "data\\sub",
            "./data",
            "a/./b",
            "a//b",
            "data/",
            "data,rw",
        ];
        for mount in bypasses {
            let spec = ExecTargetSpec::Container {
                runtime: ContainerRuntime::Docker,
                image: "ubuntu:22.04".to_owned(),
                mounts: vec![mount.to_owned()],
                allow_network: false,
                cpus: Some(2),
            };
            assert_eq!(
                spec.validate().err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput),
                "expected container mount bypass rejection for: {mount:?}"
            );
        }
    }
}
