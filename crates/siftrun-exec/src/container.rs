use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::future::{Future, poll_fn};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::pin::{Pin, pin};
use std::process::Stdio;
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use siftrun_core::{
    CancelToken, CommandExecutor, ContainerRuntime, CoreError, ExecOutcome, ExecRequest,
    ExecTargetKind, ExecTargetSpec, ExecTermination, ExperimentId, LogStream, LogStreamSink,
    MAX_TIMEOUT_SECS, validate_env_map, validate_relative_path, validate_timeout_secs,
};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::task::JoinHandle;

use crate::local::{CancelWatch, STREAM_READ_BUFFER_BYTES, format_signal_termination_line};
use crate::path_guard::{resolve_workspace_cwd, strip_windows_verbatim_prefix};
use crate::posix::is_valid_posix_env_key;

pub const DEFAULT_DOCKER_BIN: &str = "docker";
pub const DEFAULT_APPTAINER_BIN: &str = "apptainer";
pub const DEFAULT_DOCKER_KILL_TIMEOUT: Duration = Duration::from_secs(5);
pub const DOCKER_KILL_OUTPUT_LIMIT_BYTES: usize = 4_096;

const COMPLETED_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
const ABORTED_DRAIN_TIMEOUT: Duration = Duration::from_millis(250);
const CHILD_REAP_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_BOUNDED_DURATION: Duration = Duration::from_secs(MAX_TIMEOUT_SECS);

#[cfg(any(unix, windows))]
const TREE_HELPER_TIMEOUT: Duration = Duration::from_secs(5);
#[cfg(any(unix, windows))]
const DROP_POLL_INTERVAL: Duration = Duration::from_millis(10);

#[cfg(unix)]
const UNIX_TERM_GRACE_TIMEOUT: Duration = Duration::from_millis(150);
#[cfg(unix)]
const DROP_CLEANUP_TIMEOUT: Duration = Duration::from_millis(250);
#[cfg(unix)]
const UNIX_ID_HELPER_TIMEOUT: Duration = Duration::from_secs(2);
#[cfg(unix)]
const UNIX_ID_OUTPUT_LIMIT_BYTES: u64 = 64;
#[cfg(unix)]
const PROC_SELF_STATUS_READ_LIMIT_BYTES: u64 = 4_096;

#[cfg(windows)]
const WINDOWS_CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
const DROP_CLEANUP_TIMEOUT: Duration = Duration::from_millis(1000);
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContainerExecutor {
    docker_bin: OsString,
    docker_prefix_args: Vec<OsString>,
    apptainer_bin: OsString,
    apptainer_prefix_args: Vec<OsString>,
    uid_gid_override: Option<(u32, u32)>,
    kill_timeout: Duration,
}

impl Default for ContainerExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl ContainerExecutor {
    pub fn new() -> Self {
        Self {
            docker_bin: OsString::from(DEFAULT_DOCKER_BIN),
            docker_prefix_args: Vec::new(),
            apptainer_bin: OsString::from(DEFAULT_APPTAINER_BIN),
            apptainer_prefix_args: Vec::new(),
            uid_gid_override: None,
            kill_timeout: DEFAULT_DOCKER_KILL_TIMEOUT,
        }
    }

    pub fn with_docker_bin(mut self, bin: impl Into<OsString>) -> Self {
        self.docker_bin = bin.into();
        self.docker_prefix_args.clear();
        self
    }

    pub fn with_docker_command<I, S>(mut self, program: impl Into<OsString>, prefix_args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        self.docker_bin = program.into();
        self.docker_prefix_args = prefix_args.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_apptainer_bin(mut self, bin: impl Into<OsString>) -> Self {
        self.apptainer_bin = bin.into();
        self.apptainer_prefix_args.clear();
        self
    }

    pub fn with_apptainer_command<I, S>(
        mut self,
        program: impl Into<OsString>,
        prefix_args: I,
    ) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        self.apptainer_bin = program.into();
        self.apptainer_prefix_args = prefix_args.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_uid_gid_override(mut self, uid_gid: Option<(u32, u32)>) -> Self {
        self.uid_gid_override = uid_gid;
        self
    }

    pub fn with_kill_timeout(mut self, timeout: Duration) -> Self {
        self.kill_timeout = timeout.min(MAX_BOUNDED_DURATION);
        self
    }

    pub fn docker_bin(&self) -> &OsStr {
        &self.docker_bin
    }

    pub fn apptainer_bin(&self) -> &OsStr {
        &self.apptainer_bin
    }

    pub const fn uid_gid_override(&self) -> Option<(u32, u32)> {
        self.uid_gid_override
    }

    pub const fn kill_timeout(&self) -> Duration {
        self.kill_timeout
    }

    fn effective_docker_uid_gid(&self) -> Option<(u32, u32)> {
        #[cfg(unix)]
        {
            self.uid_gid_override.or_else(resolve_current_unix_uid_gid)
        }
        #[cfg(not(unix))]
        {
            self.uid_gid_override
        }
    }
}

fn is_shell_metachar(ch: char) -> bool {
    matches!(
        ch,
        ';' | '&'
            | '|'
            | '$'
            | '`'
            | '('
            | ')'
            | '<'
            | '>'
            | '\''
            | '"'
            | '\\'
            | '*'
            | '?'
            | '['
            | ']'
            | '{'
            | '}'
            | '!'
            | '~'
            | '#'
    )
}

pub fn docker_container_name(exp_id: &ExperimentId) -> String {
    let mut sanitized = String::with_capacity(exp_id.as_str().len());
    for ch in exp_id.as_str().chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            sanitized.push(ch);
        } else {
            sanitized.push('_');
        }
    }
    if sanitized.is_empty() {
        sanitized.push_str("run");
    }
    format!("siftrun-{sanitized}")
}

pub fn parse_proc_self_status_uid_gid(content: &str) -> Option<(u32, u32)> {
    let mut uid: Option<u32> = None;
    let mut gid: Option<u32> = None;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            let mut fields = rest.split_whitespace();
            let real = fields.next().and_then(|tok| tok.parse::<u32>().ok());
            let effective = fields.next().and_then(|tok| tok.parse::<u32>().ok());
            uid = effective.or(real);
        } else if let Some(rest) = line.strip_prefix("Gid:") {
            let mut fields = rest.split_whitespace();
            let real = fields.next().and_then(|tok| tok.parse::<u32>().ok());
            let effective = fields.next().and_then(|tok| tok.parse::<u32>().ok());
            gid = effective.or(real);
        }
        if uid.is_some() && gid.is_some() {
            break;
        }
    }
    match (uid, gid) {
        (Some(u), Some(g)) => Some((u, g)),
        _ => None,
    }
}

#[cfg(unix)]
fn read_proc_self_status_uid_gid() -> Option<(u32, u32)> {
    use std::io::Read as _;

    let file = std::fs::File::open("/proc/self/status").ok()?;
    let mut content = String::new();
    let mut bounded = file.take(PROC_SELF_STATUS_READ_LIMIT_BYTES);
    bounded.read_to_string(&mut content).ok()?;
    parse_proc_self_status_uid_gid(&content)
}

#[cfg(unix)]
fn run_bounded_unix_id(flag: &str) -> Option<u32> {
    use std::io::Read as _;

    let mut cmd = std::process::Command::new("id");
    cmd.arg(flag);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::null());

    let mut child = cmd.spawn().ok()?;
    let stdout_pipe = child.stdout.take()?;

    let Ok(reader) = std::thread::Builder::new()
        .name("siftrun-id-probe".to_owned())
        .spawn(move || {
            let mut buf = Vec::new();
            let mut bounded = stdout_pipe.take(UNIX_ID_OUTPUT_LIMIT_BYTES);
            let _ = bounded.read_to_end(&mut buf);
            buf
        })
    else {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    };

    let deadline = bounded_std_deadline(
        Instant::now(),
        UNIX_ID_HELPER_TIMEOUT,
        UNIX_ID_HELPER_TIMEOUT,
    );
    let exited_ok = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break false;
                }
                std::thread::sleep(DROP_POLL_INTERVAL);
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
        }
    };

    let raw_bytes = reader.join().ok()?;
    if !exited_ok {
        return None;
    }
    let text = std::str::from_utf8(&raw_bytes).ok()?;
    text.trim().parse::<u32>().ok()
}

#[cfg(unix)]
fn resolve_current_unix_uid_gid() -> Option<(u32, u32)> {
    if let Some(pair) = read_proc_self_status_uid_gid() {
        return Some(pair);
    }
    let uid = run_bounded_unix_id("-u")?;
    let gid = run_bounded_unix_id("-g")?;
    Some((uid, gid))
}

fn is_valid_cuda_device_token(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    if token.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    if let Some(rest) = token.strip_prefix("GPU-") {
        return !rest.is_empty()
            && !rest.starts_with('-')
            && !rest.ends_with('-')
            && rest.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-')
            && rest.bytes().any(|b| b.is_ascii_hexdigit());
    }
    false
}

pub fn validate_cuda_visible_devices(raw: &str) -> Result<String, CoreError> {
    if raw.is_empty() {
        return Err(CoreError::InvalidInput(
            "CUDA_VISIBLE_DEVICES must not be empty".to_owned(),
        ));
    }
    for token in raw.split(',') {
        if !is_valid_cuda_device_token(token) {
            return Err(CoreError::InvalidInput(format!(
                "invalid CUDA_VISIBLE_DEVICES token: '{token}'"
            )));
        }
    }
    Ok(raw.to_owned())
}

fn extract_validated_cuda_devices(
    env: &BTreeMap<String, String>,
) -> Result<Option<String>, CoreError> {
    let mut found: Option<&str> = None;
    for (key, value) in env {
        if key.eq_ignore_ascii_case("CUDA_VISIBLE_DEVICES") {
            if found.is_some() {
                return Err(CoreError::InvalidInput(
                    "duplicate CUDA_VISIBLE_DEVICES environment variable".to_owned(),
                ));
            }
            found = Some(value.as_str());
        }
    }
    match found {
        Some(raw) => validate_cuda_visible_devices(raw).map(Some),
        None => Ok(None),
    }
}

fn validate_container_env(env: &BTreeMap<String, String>) -> Result<(), CoreError> {
    validate_env_map(env)?;
    for (key, value) in env {
        if !is_valid_posix_env_key(key) {
            return Err(CoreError::InvalidInput(format!(
                "invalid container environment variable key: '{key}'"
            )));
        }
        if key.chars().any(char::is_control) || value.chars().any(char::is_control) {
            return Err(CoreError::InvalidInput(format!(
                "container environment variable '{key}' must not contain control characters"
            )));
        }
    }
    Ok(())
}

fn validate_container_argv(argv: &[String]) -> Result<(), CoreError> {
    if argv.is_empty() || argv[0].trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "command must contain a non-empty executable".to_owned(),
        ));
    }
    if argv.iter().any(|arg| arg.contains('\0')) {
        return Err(CoreError::InvalidInput(
            "command arguments must not contain NUL bytes".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(any(unix, windows))]
fn bounded_std_deadline(now: Instant, duration: Duration, fallback: Duration) -> Instant {
    let clamped = duration.min(MAX_BOUNDED_DURATION);
    now.checked_add(clamped)
        .or_else(|| now.checked_add(fallback))
        .unwrap_or(now)
}

#[cfg(windows)]
fn is_symlink_or_reparse_point(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt as _;

    meta.file_type().is_symlink() || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
}

#[cfg(not(windows))]
fn is_symlink_or_reparse_point(meta: &std::fs::Metadata) -> bool {
    meta.file_type().is_symlink()
}

#[cfg(windows)]
pub fn validate_apptainer_bind_host_path(host_path: &str) -> Result<(), CoreError> {
    let bytes = host_path.as_bytes();
    let rest = if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        &host_path[2..]
    } else {
        host_path
    };
    if rest.contains(':') {
        return Err(CoreError::InvalidInput(
            "apptainer --bind host path contains forbidden ':'".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn validate_apptainer_bind_host_path(host_path: &str) -> Result<(), CoreError> {
    if host_path.contains(':') {
        return Err(CoreError::InvalidInput(
            "apptainer --bind host path must not contain ':'".to_owned(),
        ));
    }
    Ok(())
}

pub fn build_apptainer_env_vars(
    env: &BTreeMap<String, String>,
) -> Result<Vec<(String, String)>, CoreError> {
    validate_container_env(env)?;
    let _ = extract_validated_cuda_devices(env)?;
    let mut mapped = Vec::with_capacity(env.len());
    for (key, value) in env {
        mapped.push((format!("APPTAINERENV_{key}"), value.clone()));
    }
    Ok(mapped)
}

fn format_host_container_path(path: &Path, label: &str) -> Result<String, CoreError> {
    let stripped = strip_windows_verbatim_prefix(path);
    let raw = stripped
        .to_str()
        .ok_or_else(|| CoreError::InvalidInput(format!("{label} path must be valid UTF-8")))?;
    let cleaned = if let Some(after_verbatim) = raw.strip_prefix(r"\\?\") {
        if after_verbatim.len() > 4 && after_verbatim.as_bytes()[..4].eq_ignore_ascii_case(br"UNC\")
        {
            format!(r"\\{}", &after_verbatim[4..])
        } else {
            let bytes = after_verbatim.as_bytes();
            let has_drive = bytes.len() >= 3
                && bytes[0].is_ascii_alphabetic()
                && bytes[1] == b':'
                && bytes[2] == b'\\';
            if has_drive {
                after_verbatim.to_owned()
            } else {
                raw.to_owned()
            }
        }
    } else {
        raw.to_owned()
    };

    if cleaned.chars().any(char::is_control) || cleaned.contains(',') {
        return Err(CoreError::InvalidInput(format!(
            "{label} canonical path contains forbidden control character or comma"
        )));
    }
    Ok(cleaned)
}

fn walk_no_symlink_or_reparse(
    canon_ws_root: &Path,
    rel_posix: &str,
    label: &str,
) -> Result<PathBuf, CoreError> {
    let mut cursor = canon_ws_root.to_path_buf();
    for segment in rel_posix.split('/') {
        cursor.push(segment);
        let meta = std::fs::symlink_metadata(&cursor).map_err(|err| {
            CoreError::ExecutionFailure(format!("failed to inspect {label} '{rel_posix}': {err}"))
        })?;
        if is_symlink_or_reparse_point(&meta) {
            return Err(CoreError::PathTraversalDenied(format!(
                "{label} '{rel_posix}' traverses symlink or reparse point at '{segment}'"
            )));
        }
    }

    let canon_target = std::fs::canonicalize(&cursor).map_err(|err| {
        CoreError::ExecutionFailure(format!(
            "failed to canonicalize {label} '{rel_posix}': {err}"
        ))
    })?;
    if !canon_target.starts_with(canon_ws_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "{label} '{rel_posix}' resolves outside workspace_root"
        )));
    }
    Ok(canon_target)
}

fn validate_relative_mount_syntax(mount: &str) -> Result<(), CoreError> {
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

struct ResolvedContainerWorkspace {
    canon_ws_root: PathBuf,
    ws_host: String,
    cwd_norm: String,
    mounts: Vec<(String, String)>,
}

fn resolve_contained_workspace_and_mounts(
    workspace_root: &Path,
    cwd_rel: &str,
    mounts: &[String],
) -> Result<ResolvedContainerWorkspace, CoreError> {
    let canon_ws_root = resolve_workspace_cwd(workspace_root, ".")?;
    let ws_host = format_host_container_path(&canon_ws_root, "workspace_root")?;

    let cwd_norm = validate_relative_path(cwd_rel)?;
    if cwd_norm.chars().any(char::is_control) {
        return Err(CoreError::InvalidInput(
            "cwd_rel must not contain control characters".to_owned(),
        ));
    }
    let _canon_cwd = resolve_workspace_cwd(workspace_root, cwd_rel)?;
    if cwd_norm != "." {
        let verified_cwd = walk_no_symlink_or_reparse(&canon_ws_root, &cwd_norm, "cwd_rel")?;
        if !verified_cwd.is_dir() {
            return Err(CoreError::InvalidInput(format!(
                "cwd_rel '{cwd_rel}' is not a directory"
            )));
        }
    }

    let mut resolved_mounts = Vec::with_capacity(mounts.len());
    for mount in mounts {
        validate_relative_mount_syntax(mount)?;
        let canon_mount = walk_no_symlink_or_reparse(&canon_ws_root, mount, "container mount")?;
        let host_mount = format_host_container_path(&canon_mount, "container mount")?;
        resolved_mounts.push((mount.clone(), host_mount));
    }

    Ok(ResolvedContainerWorkspace {
        canon_ws_root,
        ws_host,
        cwd_norm,
        mounts: resolved_mounts,
    })
}

fn resolve_apptainer_image(canon_ws_root: &Path, image: &str) -> Result<String, CoreError> {
    if image.is_empty() {
        return Err(CoreError::InvalidInput(
            "apptainer image must not be empty".to_owned(),
        ));
    }
    if image.starts_with('-') {
        return Err(CoreError::InvalidInput(
            "apptainer image must not start with '-'".to_owned(),
        ));
    }
    if image
        .chars()
        .any(|ch| ch.is_control() || ch.is_whitespace() || is_shell_metachar(ch))
    {
        return Err(CoreError::InvalidInput(
            "apptainer image contains forbidden characters".to_owned(),
        ));
    }
    if image.contains("..") {
        return Err(CoreError::PathTraversalDenied(
            "apptainer image must not contain '..'".to_owned(),
        ));
    }
    if image.to_ascii_lowercase().contains("docker.sock") {
        return Err(CoreError::InvalidInput(
            "apptainer image must not reference docker.sock".to_owned(),
        ));
    }

    if let Some(rest) = image.strip_prefix("docker://") {
        if rest.is_empty()
            || rest.starts_with('-')
            || rest.starts_with('/')
            || rest.contains('\\')
            || rest.contains(',')
            || rest.contains("..")
        {
            return Err(CoreError::InvalidInput(format!(
                "invalid apptainer docker:// image reference: '{image}'"
            )));
        }
        return Ok(image.to_owned());
    }

    if image.contains("://") {
        return Err(CoreError::InvalidInput(format!(
            "unsupported apptainer image URI scheme: '{image}'"
        )));
    }
    if image.starts_with('/') || image.starts_with('\\') {
        return Err(CoreError::PathTraversalDenied(format!(
            "apptainer .sif image must be workspace-relative: '{image}'"
        )));
    }
    let img_bytes = image.as_bytes();
    if img_bytes.len() >= 2 && img_bytes[1] == b':' {
        return Err(CoreError::PathTraversalDenied(format!(
            "apptainer .sif image must not use drive prefix: '{image}'"
        )));
    }
    if image.contains('\\') || image.contains(':') || image.contains(',') {
        return Err(CoreError::InvalidInput(format!(
            "apptainer .sif image path contains forbidden characters: '{image}'"
        )));
    }
    for segment in image.split('/') {
        if segment.is_empty() || segment == "." {
            return Err(CoreError::InvalidInput(format!(
                "apptainer .sif image must be a canonical relative path: '{image}'"
            )));
        }
        if segment == ".." {
            return Err(CoreError::PathTraversalDenied(format!(
                "apptainer .sif image must not contain '..': '{image}'"
            )));
        }
    }
    let normalized = validate_relative_path(image)?;
    if normalized == "." || normalized != image {
        return Err(CoreError::InvalidInput(format!(
            "apptainer .sif image must be a canonical relative path: '{image}'"
        )));
    }
    let file_name = normalized.rsplit('/').next().unwrap_or("");
    if !file_name.ends_with(".sif") || file_name == ".sif" {
        return Err(CoreError::InvalidInput(format!(
            "apptainer local image must have a .sif extension: '{image}'"
        )));
    }

    let canon_sif = walk_no_symlink_or_reparse(canon_ws_root, &normalized, "apptainer image")?;
    if !canon_sif.is_file() {
        return Err(CoreError::InvalidInput(format!(
            "apptainer .sif image is not a regular file: '{image}'"
        )));
    }
    format_host_container_path(&canon_sif, "apptainer image")
}

pub fn build_docker_run_args(
    request: &ExecRequest,
    uid_gid: Option<(u32, u32)>,
) -> Result<Vec<String>, CoreError> {
    let (image, mounts, allow_network, cpus) = match &request.target {
        ExecTargetSpec::Container {
            runtime: ContainerRuntime::Docker,
            image,
            mounts,
            allow_network,
            cpus,
        } => (image, mounts, *allow_network, *cpus),
        _ => {
            return Err(CoreError::InvalidInput(
                "build_docker_run_args requires a docker container target".to_owned(),
            ));
        }
    };

    request.target.validate()?;
    validate_container_argv(&request.command)?;
    validate_timeout_secs(request.timeout_secs)?;
    validate_container_env(&request.env)?;
    let validated_cuda = extract_validated_cuda_devices(&request.env)?;

    let resolved =
        resolve_contained_workspace_and_mounts(&request.workspace_root, &request.cwd_rel, mounts)?;
    let ws_host = resolved.ws_host;
    let cwd_norm = resolved.cwd_norm;
    let resolved_mounts = resolved.mounts;

    let container_name = docker_container_name(&request.exp_id);
    let container_workdir = if cwd_norm == "." {
        "/workspace".to_owned()
    } else {
        format!("/workspace/{cwd_norm}")
    };

    let mut args = Vec::with_capacity(
        16 + resolved_mounts.len() * 2 + request.env.len() * 2 + request.command.len(),
    );
    args.push("run".to_owned());
    args.push("--rm".to_owned());
    args.push("--name".to_owned());
    args.push(container_name);

    if let Some((uid, gid)) = uid_gid {
        args.push("--user".to_owned());
        args.push(format!("{uid}:{gid}"));
    }

    args.push("--mount".to_owned());
    args.push(format!("type=bind,src={ws_host},dst=/workspace"));

    for (rel_mount, host_mount) in resolved_mounts {
        args.push("--mount".to_owned());
        args.push(format!(
            "type=bind,src={host_mount},dst=/workspace/{rel_mount}"
        ));
    }

    args.push("-w".to_owned());
    args.push(container_workdir);

    if !allow_network {
        args.push("--network".to_owned());
        args.push("none".to_owned());
    }

    if let Some(cpu_count) = cpus {
        args.push("--cpus".to_owned());
        args.push(cpu_count.to_string());
    }

    if let Some(cuda_value) = validated_cuda {
        args.push("--gpus".to_owned());
        args.push(format!("device={cuda_value}"));
    }

    for (key, value) in &request.env {
        args.push("-e".to_owned());
        args.push(format!("{key}={value}"));
    }

    args.push(image.clone());
    args.extend(request.command.iter().cloned());

    Ok(args)
}

pub fn build_apptainer_exec_args(request: &ExecRequest) -> Result<Vec<String>, CoreError> {
    let (image, mounts, allow_network) = match &request.target {
        ExecTargetSpec::Container {
            runtime: ContainerRuntime::Apptainer,
            image,
            mounts,
            allow_network,
            cpus: _,
        } => (image, mounts, *allow_network),
        _ => {
            return Err(CoreError::InvalidInput(
                "build_apptainer_exec_args requires an apptainer container target".to_owned(),
            ));
        }
    };

    request.target.validate()?;
    validate_container_argv(&request.command)?;
    validate_timeout_secs(request.timeout_secs)?;
    validate_container_env(&request.env)?;
    let validated_cuda = extract_validated_cuda_devices(&request.env)?;

    let resolved =
        resolve_contained_workspace_and_mounts(&request.workspace_root, &request.cwd_rel, mounts)?;
    let resolved_image = resolve_apptainer_image(&resolved.canon_ws_root, image)?;
    let ws_host = resolved.ws_host;
    let cwd_norm = resolved.cwd_norm;
    let resolved_mounts = resolved.mounts;

    validate_apptainer_bind_host_path(&ws_host)?;
    for (_rel_mount, host_mount) in &resolved_mounts {
        validate_apptainer_bind_host_path(host_mount)?;
    }

    let container_workdir = if cwd_norm == "." {
        "/workspace".to_owned()
    } else {
        format!("/workspace/{cwd_norm}")
    };

    let mut args = Vec::with_capacity(14 + resolved_mounts.len() * 2 + request.command.len());
    args.push("exec".to_owned());
    args.push("--containall".to_owned());
    args.push("--no-home".to_owned());

    args.push("--bind".to_owned());
    args.push(format!("{ws_host}:/workspace"));

    for (rel_mount, host_mount) in resolved_mounts {
        args.push("--bind".to_owned());
        args.push(format!("{host_mount}:/workspace/{rel_mount}"));
    }

    args.push("--pwd".to_owned());
    args.push(container_workdir);

    if !allow_network {
        args.push("--net".to_owned());
        args.push("--network".to_owned());
        args.push("none".to_owned());
    }

    if validated_cuda.is_some() {
        args.push("--nv".to_owned());
    }

    args.push(resolved_image);
    args.extend(request.command.iter().cloned());

    Ok(args)
}

enum ContainerWaitRace {
    Exited(std::io::Result<std::process::ExitStatus>),
    Cancelled,
    TimedOut,
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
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

struct ContainerChildGuard {
    pid: Option<u32>,
    child: Child,
    disarmed: bool,
}

impl ContainerChildGuard {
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

impl Drop for ContainerChildGuard {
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

    let bounded_timeout = timeout.min(MAX_BOUNDED_DURATION);
    match tokio::time::timeout(bounded_timeout, helper.wait()).await {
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

    let deadline = bounded_std_deadline(Instant::now(), timeout, DROP_CLEANUP_TIMEOUT);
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

async fn read_bounded_and_drain_pipe_async<R>(mut pipe: R, limit: u64) -> Vec<u8>
where
    R: AsyncRead + Unpin,
{
    let mut buffer = Vec::new();
    let mut bounded = (&mut pipe).take(limit);
    let _ = bounded.read_to_end(&mut buffer).await;
    let mut scratch = [0u8; DOCKER_KILL_OUTPUT_LIMIT_BYTES];
    loop {
        match pipe.read(&mut scratch).await {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
    }
    buffer
}

async fn run_bounded_docker_kill(
    docker_bin: &OsStr,
    docker_prefix_args: &[OsString],
    container_name: &str,
    timeout: Duration,
) -> bool {
    let mut cmd = Command::new(docker_bin);
    cmd.args(docker_prefix_args);
    cmd.arg("kill");
    cmd.arg(container_name);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    cmd.kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(WINDOWS_CREATE_NO_WINDOW);

    let Ok(mut helper) = cmd.spawn() else {
        return false;
    };

    let limit = DOCKER_KILL_OUTPUT_LIMIT_BYTES as u64;
    let stdout_task = helper
        .stdout
        .take()
        .map(|pipe| tokio::spawn(read_bounded_and_drain_pipe_async(pipe, limit)));
    let stderr_task = helper
        .stderr
        .take()
        .map(|pipe| tokio::spawn(read_bounded_and_drain_pipe_async(pipe, limit)));

    let bounded_timeout = timeout.min(MAX_BOUNDED_DURATION);
    let succeeded = match tokio::time::timeout(bounded_timeout, helper.wait()).await {
        Ok(Ok(status)) => status.success(),
        Ok(Err(_)) => false,
        Err(_) => {
            let _ = helper.kill().await;
            let _ = tokio::time::timeout(CHILD_REAP_TIMEOUT, helper.wait()).await;
            false
        }
    };

    for task in [stdout_task, stderr_task].into_iter().flatten() {
        let mut handle = task;
        if tokio::time::timeout(ABORTED_DRAIN_TIMEOUT, &mut handle)
            .await
            .is_err()
        {
            handle.abort();
            let _ = handle.await;
        }
    }

    succeeded
}

async fn wait_child_or_abort(
    child: &mut Child,
    cancel_watch: &mut CancelWatch,
    timeout_dur: Duration,
) -> ContainerWaitRace {
    let mut wait_fut = pin!(child.wait());
    let mut sleep_fut = pin!(tokio::time::sleep(timeout_dur));

    poll_fn(|cx| {
        if let Poll::Ready(result) = wait_fut.as_mut().poll(cx) {
            return Poll::Ready(ContainerWaitRace::Exited(result));
        }
        if cancel_watch.poll_cancelled(cx).is_ready() {
            return Poll::Ready(ContainerWaitRace::Cancelled);
        }
        if sleep_fut.as_mut().poll(cx).is_ready() {
            return Poll::Ready(ContainerWaitRace::TimedOut);
        }
        Poll::Pending
    })
    .await
}

async fn execute_container(
    executor: &ContainerExecutor,
    request: &ExecRequest,
    cancel: CancelToken,
    sink: Arc<dyn LogStreamSink>,
) -> Result<ExecOutcome, CoreError> {
    let runtime = match &request.target {
        ExecTargetSpec::Container { runtime, .. } => *runtime,
        _ => {
            return Err(CoreError::InvalidInput(
                "ContainerExecutor only accepts container execution targets".to_owned(),
            ));
        }
    };

    let (bin, prefix_args, args, container_name, extra_child_env) = match runtime {
        ContainerRuntime::Docker => {
            let uid_gid = executor.effective_docker_uid_gid();
            let built_args = build_docker_run_args(request, uid_gid)?;
            (
                executor.docker_bin.as_os_str(),
                executor.docker_prefix_args.as_slice(),
                built_args,
                Some(docker_container_name(&request.exp_id)),
                Vec::new(),
            )
        }
        ContainerRuntime::Apptainer => {
            let built_args = build_apptainer_exec_args(request)?;
            let apptainer_env = build_apptainer_env_vars(&request.env)?;
            (
                executor.apptainer_bin.as_os_str(),
                executor.apptainer_prefix_args.as_slice(),
                built_args,
                None,
                apptainer_env,
            )
        }
    };

    if cancel.is_cancelled() {
        return Ok(ExecOutcome {
            exit_code: None,
            os_pid: None,
            termination: ExecTermination::Cancelled,
            duration_ms: 0,
        });
    }

    let mut cmd = Command::new(bin);
    cmd.args(prefix_args);
    cmd.args(&args);
    if runtime == ContainerRuntime::Apptainer {
        for (existing_key, _) in std::env::vars_os() {
            let upper = existing_key.to_string_lossy().to_ascii_uppercase();
            if upper.starts_with("APPTAINERENV_") || upper.starts_with("SINGULARITYENV_") {
                cmd.env_remove(&existing_key);
            }
        }
        for (key, value) in &extra_child_env {
            cmd.env(key, value);
        }
    }
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    cmd.kill_on_drop(true);
    configure_process_tree(&mut cmd);

    let start = Instant::now();
    let child = cmd.spawn().map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            CoreError::ExecutionFailure(format!(
                "container_runtime_unavailable: {} not found on PATH",
                runtime.as_str()
            ))
        } else {
            CoreError::ExecutionFailure(format!(
                "failed to spawn {} container runtime: {err}",
                runtime.as_str()
            ))
        }
    })?;

    let mut child_guard = ContainerChildGuard::new(child);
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
        ContainerWaitRace::Exited(Ok(status)) => {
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
        ContainerWaitRace::Exited(Err(err)) => {
            if let Some(ref name) = container_name {
                let _ = run_bounded_docker_kill(
                    executor.docker_bin.as_os_str(),
                    executor.docker_prefix_args.as_slice(),
                    name,
                    executor.kill_timeout,
                )
                .await;
            }
            terminate_process_tree(child_guard.child_mut(), os_pid).await;
            child_guard.disarm();
            drop(child_guard);
            stdout_task.drain(ABORTED_DRAIN_TIMEOUT).await;
            stderr_task.drain(ABORTED_DRAIN_TIMEOUT).await;
            Err(CoreError::ExecutionFailure(format!(
                "failed waiting on {} container process: {err}",
                runtime.as_str()
            )))
        }
        ContainerWaitRace::Cancelled => {
            if let Some(ref name) = container_name {
                let _ = run_bounded_docker_kill(
                    executor.docker_bin.as_os_str(),
                    executor.docker_prefix_args.as_slice(),
                    name,
                    executor.kill_timeout,
                )
                .await;
            }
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
        ContainerWaitRace::TimedOut => {
            if let Some(ref name) = container_name {
                let _ = run_bounded_docker_kill(
                    executor.docker_bin.as_os_str(),
                    executor.docker_prefix_args.as_slice(),
                    name,
                    executor.kill_timeout,
                )
                .await;
            }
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

impl CommandExecutor for ContainerExecutor {
    fn target_kind(&self) -> ExecTargetKind {
        ExecTargetKind::Container
    }

    fn execute<'a>(
        &'a self,
        request: &'a ExecRequest,
        cancel: CancelToken,
        sink: Arc<dyn LogStreamSink>,
    ) -> Pin<Box<dyn Future<Output = Result<ExecOutcome, CoreError>> + Send + 'a>> {
        Box::pin(execute_container(self, request, cancel, sink))
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use siftrun_core::{ErrorCode, ExperimentId};

    use super::{
        ContainerExecutor, DEFAULT_APPTAINER_BIN, DEFAULT_DOCKER_BIN, DEFAULT_DOCKER_KILL_TIMEOUT,
        docker_container_name, parse_proc_self_status_uid_gid, validate_cuda_visible_devices,
    };

    #[test]
    fn container_executor_builder_defaults_and_overrides() {
        let default_exec = ContainerExecutor::new();
        assert_eq!(default_exec, ContainerExecutor::default());
        assert_eq!(default_exec.docker_bin(), DEFAULT_DOCKER_BIN);
        assert_eq!(default_exec.apptainer_bin(), DEFAULT_APPTAINER_BIN);
        assert_eq!(default_exec.uid_gid_override(), None);
        assert_eq!(default_exec.kill_timeout(), DEFAULT_DOCKER_KILL_TIMEOUT);

        let custom = ContainerExecutor::new()
            .with_docker_bin("custom-docker")
            .with_apptainer_bin("custom-apptainer")
            .with_uid_gid_override(Some((1000, 1001)))
            .with_kill_timeout(std::time::Duration::from_secs(2));
        assert_eq!(custom.docker_bin(), "custom-docker");
        assert_eq!(custom.apptainer_bin(), "custom-apptainer");
        assert_eq!(custom.uid_gid_override(), Some((1000, 1001)));
        assert_eq!(custom.kill_timeout(), std::time::Duration::from_secs(2));
    }

    #[test]
    fn docker_container_name_prefixes_experiment_id() -> Result<(), Box<dyn Error>> {
        let exp = ExperimentId::new("exp_train-01")?;
        assert_eq!(docker_container_name(&exp), "siftrun-exp_train-01");
        Ok(())
    }

    #[test]
    fn parse_proc_self_status_uid_gid_extracts_effective_ids() {
        let sample = "Name:\tsiftrun\nUmask:\t0022\nUid:\t1000\t1001\t1001\t1001\nGid:\t2000\t2002\t2002\t2002\n";
        assert_eq!(parse_proc_self_status_uid_gid(sample), Some((1001, 2002)));
        assert_eq!(
            parse_proc_self_status_uid_gid("Uid:\t500\nGid:\t600\n"),
            Some((500, 600))
        );
        assert_eq!(parse_proc_self_status_uid_gid("Uid:\t500\n"), None);
        assert_eq!(parse_proc_self_status_uid_gid(""), None);
    }

    #[test]
    fn validate_cuda_visible_devices_accepts_digits_and_uuids_and_rejects_injections()
    -> Result<(), Box<dyn Error>> {
        for valid in [
            "0",
            "0,1",
            "0,2,3",
            "GPU-12345678-1234-1234-1234-123456789abc",
            "0,GPU-ABCDEF01-2345-6789-abcd-ef0123456789",
        ] {
            assert_eq!(validate_cuda_visible_devices(valid)?, valid);
        }

        for invalid in [
            "",
            " ",
            ",",
            "0,",
            ",0",
            "0,,1",
            "0, 1",
            "0,capabilities=utility",
            "0;id",
            "0\"--privileged",
            "\"0\"",
            "all",
            "GPU-",
            "GPU---",
            "GPU-1234-",
            "GPU-ZZZZ",
            "-1",
            "0\n1",
        ] {
            let err = validate_cuda_visible_devices(invalid)
                .err()
                .ok_or_else(|| {
                    format!("expected rejection for CUDA_VISIBLE_DEVICES={invalid:?}")
                })?;
            assert_eq!(err.code(), ErrorCode::InvalidInput, "raw={invalid:?}");
        }
        Ok(())
    }
}
