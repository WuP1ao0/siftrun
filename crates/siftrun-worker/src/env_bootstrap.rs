use std::collections::{BTreeMap, HashSet};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use siftrun_core::{
    CoreError, DEFAULT_BOOTSTRAP_TIMEOUT_SECS, EnvBootstrapAction, EnvBootstrapResult,
    EnvManagerKind, EnvMode, InstallPlan, MAX_INSTALL_STDOUT_BYTES, MAX_TIMEOUT_SECS,
    truncate_utf8_bytes,
};
use tokio::io::{AsyncRead, AsyncReadExt};

pub const MAX_MISSING_PACKAGES: usize = 64;
pub const MAX_PACKAGE_NAME_LEN: usize = 64;
pub const TOOL_PROBE_TIMEOUT_MS: u64 = 1_000;
pub const TOOL_PROBE_MAX_OUTPUT_BYTES: usize = 4_096;
pub const FAILURE_TAIL_LINES: usize = 20;

const DRAIN_SCRATCH_BYTES: usize = 4_096;
const FAILURE_TAIL_BUFFER_BYTES: usize = 8_192;
const MAX_FAILURE_MESSAGE_BYTES: usize = 2_048;
const CHILD_EXIT_POLL_INTERVAL: Duration = Duration::from_millis(5);
const PIPE_DRAIN_GRACE: Duration = Duration::from_secs(2);
const PIPE_TIMEOUT_GRACE: Duration = Duration::from_millis(250);
const PROBE_THREAD_GRACE: Duration = Duration::from_millis(50);

#[cfg(windows)]
const WINDOWS_CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
const WINDOWS_MAX_PATH_UTF16: usize = 260;
#[cfg(windows)]
const VENV_BIN_SUBDIR: &str = "Scripts";
#[cfg(not(windows))]
const VENV_BIN_SUBDIR: &str = "bin";
#[cfg(windows)]
const VENV_PYTHON_EXE: &str = "python.exe";
#[cfg(not(windows))]
const VENV_PYTHON_EXE: &str = "python";
#[cfg(windows)]
const PATH_LIST_SEP: char = ';';
#[cfg(not(windows))]
const PATH_LIST_SEP: char = ':';

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AvailableEnvTools {
    pub uv: Option<PathBuf>,
    pub python: Option<PathBuf>,
    pub mamba: Option<PathBuf>,
    pub conda: Option<PathBuf>,
}

pub trait EnvToolsProbe: Send + Sync {
    fn probe_tools(&self) -> AvailableEnvTools;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SystemEnvToolsProbe;

impl EnvToolsProbe for SystemEnvToolsProbe {
    fn probe_tools(&self) -> AvailableEnvTools {
        let timeout = Duration::from_millis(TOOL_PROBE_TIMEOUT_MS);
        let python_candidates: &[&str] = if cfg!(windows) {
            &["python", "python3"]
        } else {
            &["python3", "python"]
        };
        AvailableEnvTools {
            uv: probe_first_available(&["uv"], timeout),
            python: probe_first_available(python_candidates, timeout),
            mamba: probe_first_available(&["mamba"], timeout),
            conda: probe_first_available(&["conda"], timeout),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvBootstrapOptions {
    pub manager: EnvManagerKind,
    pub dry_run: bool,
    pub missing_packages: Vec<String>,
    pub timeout: Duration,
}

impl Default for EnvBootstrapOptions {
    fn default() -> Self {
        Self {
            manager: EnvManagerKind::Auto,
            dry_run: false,
            missing_packages: Vec::new(),
            timeout: Duration::from_secs(DEFAULT_BOOTSTRAP_TIMEOUT_SECS),
        }
    }
}

struct VenvLocation {
    venv_dir: PathBuf,
    bin_dir: PathBuf,
    python_path: PathBuf,
}

struct WorkspaceEnvLayout {
    existing_venv: Option<VenvLocation>,
    has_pyproject: bool,
    has_uv_lock: bool,
    has_requirements: bool,
    has_environment_yml: bool,
}

struct BoundedPipeOutput {
    tail: Vec<u8>,
}

fn probe_first_available(candidates: &[&str], timeout: Duration) -> Option<PathBuf> {
    for &candidate in candidates {
        if probe_command_version(candidate, timeout) {
            return Some(PathBuf::from(candidate));
        }
    }
    None
}

fn terminate_and_reap_sync(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn clamp_probe_timeout(timeout: Duration) -> Duration {
    timeout.min(Duration::from_secs(MAX_TIMEOUT_SECS))
}

fn clamp_bootstrap_timeout(timeout: Duration) -> Duration {
    if timeout.is_zero() {
        Duration::from_secs(DEFAULT_BOOTSTRAP_TIMEOUT_SECS)
    } else {
        timeout.min(Duration::from_secs(MAX_TIMEOUT_SECS))
    }
}

fn wait_child_until_deadline_sync(
    child: &mut Child,
    deadline: Option<Instant>,
) -> Option<ExitStatus> {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status),
            Ok(None) => {
                let sleep_for = match deadline {
                    Some(limit) => {
                        let now = Instant::now();
                        if now >= limit {
                            terminate_and_reap_sync(child);
                            return None;
                        }
                        limit
                            .saturating_duration_since(now)
                            .min(CHILD_EXIT_POLL_INTERVAL)
                    }
                    None => CHILD_EXIT_POLL_INTERVAL,
                };
                std::thread::sleep(sleep_for);
            }
            Err(_) => {
                terminate_and_reap_sync(child);
                return None;
            }
        }
    }
}

fn read_bounded_and_drain_sync<R: Read>(mut pipe: R, limit: usize) -> std::io::Result<Vec<u8>> {
    let cap = u64::try_from(limit).unwrap_or(u64::MAX);
    let mut captured = Vec::new();
    pipe.by_ref().take(cap).read_to_end(&mut captured)?;
    let mut scratch = [0u8; DRAIN_SCRATCH_BYTES];
    loop {
        match pipe.read(&mut scratch) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(captured)
}

fn spawn_sync_pipe_drain<R: Read + Send + 'static>(
    name: &str,
    pipe: R,
    limit: usize,
) -> Option<mpsc::Receiver<std::io::Result<Vec<u8>>>> {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || {
            let _ = tx.send(read_bounded_and_drain_sync(pipe, limit));
        })
        .ok()?;
    Some(rx)
}

fn probe_command_version(binary: &str, timeout: Duration) -> bool {
    #[cfg(windows)]
    use std::os::windows::process::CommandExt as _;

    let mut cmd = Command::new(binary);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(WINDOWS_CREATE_NO_WINDOW);

    let Ok(mut child) = cmd.spawn() else {
        return false;
    };

    let stdout_rx = child.stdout.take().and_then(|pipe| {
        spawn_sync_pipe_drain("siftrun-probe-out", pipe, TOOL_PROBE_MAX_OUTPUT_BYTES)
    });
    let stderr_rx = child.stderr.take().and_then(|pipe| {
        spawn_sync_pipe_drain("siftrun-probe-err", pipe, TOOL_PROBE_MAX_OUTPUT_BYTES)
    });

    let bounded_timeout = clamp_probe_timeout(timeout);
    let deadline = Instant::now().checked_add(bounded_timeout);
    let Some(status) = wait_child_until_deadline_sync(&mut child, deadline) else {
        return false;
    };

    let grace = match deadline {
        Some(limit) => limit
            .saturating_duration_since(Instant::now())
            .min(PROBE_THREAD_GRACE),
        None => PROBE_THREAD_GRACE,
    };
    if let Some(rx) = stdout_rx {
        let _ = rx.recv_timeout(grace);
    }
    if let Some(rx) = stderr_rx {
        let _ = rx.recv_timeout(grace);
    }

    status.success()
}

#[cfg(windows)]
fn is_symlink_or_reparse(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt as _;

    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    meta.file_type().is_symlink() || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
}

#[cfg(not(windows))]
fn is_symlink_or_reparse(meta: &std::fs::Metadata) -> bool {
    meta.file_type().is_symlink()
}

#[cfg(windows)]
fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };
    let Some(after_verbatim) = raw.strip_prefix(r"\\?\") else {
        return path.to_path_buf();
    };
    if after_verbatim.len() > 4 && after_verbatim.as_bytes()[..4].eq_ignore_ascii_case(br"UNC\") {
        let rest = &after_verbatim[4..];
        let stripped = format!(r"\\{rest}");
        if stripped.encode_utf16().count() < WINDOWS_MAX_PATH_UTF16 {
            return PathBuf::from(stripped);
        }
        return path.to_path_buf();
    }
    let bytes = after_verbatim.as_bytes();
    let has_drive_prefix =
        bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && bytes[2] == b'\\';
    if has_drive_prefix && after_verbatim.encode_utf16().count() < WINDOWS_MAX_PATH_UTF16 {
        return PathBuf::from(after_verbatim);
    }
    path.to_path_buf()
}

#[cfg(not(windows))]
fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    path.to_path_buf()
}

fn format_clean_path(path: &Path) -> String {
    strip_windows_verbatim_prefix(path)
        .to_string_lossy()
        .into_owned()
}

fn canonicalize_workspace_root(workspace_root: &Path) -> Result<PathBuf, CoreError> {
    let meta = std::fs::metadata(workspace_root).map_err(|err| {
        CoreError::InvalidInput(format!(
            "workspace_root is inaccessible '{}': {err}",
            workspace_root.display()
        ))
    })?;
    if !meta.is_dir() {
        return Err(CoreError::InvalidInput(format!(
            "workspace_root is not a directory: {}",
            workspace_root.display()
        )));
    }
    workspace_root.canonicalize().map_err(|err| {
        CoreError::StorageFailure(format!("failed to canonicalize workspace_root: {err}"))
    })
}

fn inspect_contained_manifest_file(
    canon_ws_root: &Path,
    rel_name: &str,
) -> Result<bool, CoreError> {
    let path = canon_ws_root.join(rel_name);
    let meta = match std::fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(CoreError::StorageFailure(format!(
                "failed to inspect workspace manifest '{rel_name}': {err}"
            )));
        }
    };
    if is_symlink_or_reparse(&meta) {
        return Err(CoreError::PathTraversalDenied(format!(
            "workspace manifest '{rel_name}' must not be a symlink or reparse point"
        )));
    }
    let canon_file = path.canonicalize().map_err(|err| {
        CoreError::PathTraversalDenied(format!(
            "failed to resolve workspace manifest '{rel_name}': {err}"
        ))
    })?;
    if !canon_file.starts_with(canon_ws_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "workspace manifest '{rel_name}' escapes workspace_root"
        )));
    }
    Ok(meta.file_type().is_file())
}

fn verify_contained_directory(
    path: &Path,
    canon_ws_root: &Path,
    label: &str,
) -> Result<Option<PathBuf>, CoreError> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(CoreError::StorageFailure(format!(
                "failed to inspect workspace directory '{label}': {err}"
            )));
        }
    };
    if is_symlink_or_reparse(&meta) {
        return Err(CoreError::PathTraversalDenied(format!(
            "workspace directory '{label}' must not be a symlink or reparse point"
        )));
    }
    if !meta.file_type().is_dir() {
        return Err(CoreError::PathTraversalDenied(format!(
            "workspace path '{label}' must be a real directory"
        )));
    }
    let canon_dir = path.canonicalize().map_err(|err| {
        CoreError::PathTraversalDenied(format!(
            "failed to resolve workspace directory '{label}': {err}"
        ))
    })?;
    if !canon_dir.starts_with(canon_ws_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "workspace directory '{label}' escapes workspace_root"
        )));
    }
    Ok(Some(canon_dir))
}

#[cfg(windows)]
fn verify_venv_python_entry(
    candidate: &Path,
    canon_ws_root: &Path,
    label: &str,
) -> Result<bool, CoreError> {
    let meta = match std::fs::symlink_metadata(candidate) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(CoreError::StorageFailure(format!(
                "failed to inspect '{label}': {err}"
            )));
        }
    };
    if is_symlink_or_reparse(&meta) {
        return Err(CoreError::PathTraversalDenied(format!(
            "venv interpreter '{label}' must not be a symlink or reparse point"
        )));
    }
    if !meta.file_type().is_file() {
        return Err(CoreError::PathTraversalDenied(format!(
            "venv interpreter '{label}' must be a regular file"
        )));
    }
    let canon_target = candidate.canonicalize().map_err(|err| {
        CoreError::PathTraversalDenied(format!(
            "failed to resolve venv interpreter '{label}': {err}"
        ))
    })?;
    if !canon_target.starts_with(canon_ws_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "venv interpreter '{label}' escapes workspace_root"
        )));
    }
    Ok(true)
}

#[cfg(not(windows))]
fn verify_venv_python_entry(
    candidate: &Path,
    _canon_ws_root: &Path,
    label: &str,
) -> Result<bool, CoreError> {
    match std::fs::symlink_metadata(candidate) {
        Ok(_) => {}
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(CoreError::StorageFailure(format!(
                "failed to inspect '{label}': {err}"
            )));
        }
    }
    let target_meta = std::fs::metadata(candidate).map_err(|err| {
        CoreError::PathTraversalDenied(format!(
            "venv interpreter '{label}' target is inaccessible or dangling: {err}"
        ))
    })?;
    if !target_meta.is_file() {
        return Err(CoreError::PathTraversalDenied(format!(
            "venv interpreter '{label}' must resolve to a regular file"
        )));
    }
    Ok(true)
}

fn inspect_existing_venv(canon_ws_root: &Path) -> Result<Option<VenvLocation>, CoreError> {
    let venv_path = canon_ws_root.join(".venv");
    let Some(canon_venv) = verify_contained_directory(&venv_path, canon_ws_root, ".venv")? else {
        return Ok(None);
    };
    let bin_label = format!(".venv/{VENV_BIN_SUBDIR}");
    let bin_path = canon_venv.join(VENV_BIN_SUBDIR);
    if let Some(canon_bin) = verify_contained_directory(&bin_path, canon_ws_root, &bin_label)? {
        if !canon_bin.starts_with(&canon_venv) {
            return Err(CoreError::PathTraversalDenied(format!(
                "workspace directory '{bin_label}' escapes .venv"
            )));
        }
        let python_path = canon_bin.join(VENV_PYTHON_EXE);
        let python_label = format!("{bin_label}/{VENV_PYTHON_EXE}");
        if verify_venv_python_entry(&python_path, canon_ws_root, &python_label)? {
            return Ok(Some(VenvLocation {
                venv_dir: canon_venv,
                bin_dir: canon_bin,
                python_path,
            }));
        }
    }
    #[cfg(windows)]
    {
        let conda_python = canon_venv.join("python.exe");
        if verify_venv_python_entry(&conda_python, canon_ws_root, ".venv/python.exe")? {
            return Ok(Some(VenvLocation {
                venv_dir: canon_venv.clone(),
                bin_dir: canon_venv,
                python_path: conda_python,
            }));
        }
    }
    Ok(None)
}

fn inspect_workspace_env_layout(canon_ws_root: &Path) -> Result<WorkspaceEnvLayout, CoreError> {
    let existing_venv = inspect_existing_venv(canon_ws_root)?;
    let has_pyproject = inspect_contained_manifest_file(canon_ws_root, "pyproject.toml")?;
    let has_uv_lock = inspect_contained_manifest_file(canon_ws_root, "uv.lock")?;
    let has_requirements = inspect_contained_manifest_file(canon_ws_root, "requirements.txt")?;
    let has_environment_yml = inspect_contained_manifest_file(canon_ws_root, "environment.yml")?;
    Ok(WorkspaceEnvLayout {
        existing_venv,
        has_pyproject,
        has_uv_lock,
        has_requirements,
        has_environment_yml,
    })
}

pub fn validate_package_name(raw: &str) -> Result<String, CoreError> {
    let bytes = raw.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_PACKAGE_NAME_LEN {
        return Err(CoreError::InvalidInput(format!(
            "package name length must be 1..={MAX_PACKAGE_NAME_LEN}"
        )));
    }
    if raw.contains("..") || raw.contains("://") {
        return Err(CoreError::InvalidInput(format!(
            "package name contains forbidden sequence: {raw}"
        )));
    }
    let Some(&first) = bytes.first() else {
        return Err(CoreError::InvalidInput(
            "package name must not be empty".to_owned(),
        ));
    };
    let Some(&last) = bytes.last() else {
        return Err(CoreError::InvalidInput(
            "package name must not be empty".to_owned(),
        ));
    };
    if !first.is_ascii_alphanumeric() || !last.is_ascii_alphanumeric() {
        return Err(CoreError::InvalidInput(format!(
            "package name must start and end with ASCII alphanumeric character: {raw}"
        )));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    {
        return Err(CoreError::InvalidInput(format!(
            "package name contains disallowed characters: {raw}"
        )));
    }
    Ok(raw.to_owned())
}

pub fn validate_and_dedup_missing_packages(
    missing_packages: &[String],
) -> Result<Vec<String>, CoreError> {
    if missing_packages.len() > MAX_MISSING_PACKAGES {
        return Err(CoreError::InvalidInput(format!(
            "missing_packages count {} exceeds limit {MAX_MISSING_PACKAGES}",
            missing_packages.len()
        )));
    }
    let mut seen = HashSet::with_capacity(missing_packages.len());
    let mut deduped = Vec::with_capacity(missing_packages.len());
    for raw in missing_packages {
        let valid = validate_package_name(raw)?;
        if seen.insert(valid.clone()) {
            deduped.push(valid);
        }
    }
    Ok(deduped)
}

fn expected_venv_python_str(canon_ws_root: &Path) -> String {
    format_clean_path(
        &canon_ws_root
            .join(".venv")
            .join(VENV_BIN_SUBDIR)
            .join(VENV_PYTHON_EXE),
    )
}

fn expected_conda_python_str(canon_ws_root: &Path) -> String {
    #[cfg(windows)]
    {
        format_clean_path(&canon_ws_root.join(".venv").join("python.exe"))
    }
    #[cfg(not(windows))]
    {
        expected_venv_python_str(canon_ws_root)
    }
}

fn build_uv_pip_install_step(uv_bin: &str, venv_py: &str, pkgs: &[String]) -> Vec<String> {
    let mut step = Vec::with_capacity(5 + pkgs.len());
    step.push(uv_bin.to_owned());
    step.push("pip".to_owned());
    step.push("install".to_owned());
    step.push("--python".to_owned());
    step.push(venv_py.to_owned());
    step.extend(pkgs.iter().cloned());
    step
}

fn build_venv_pip_install_step(venv_py: &str, pkgs: &[String]) -> Vec<String> {
    let mut step = Vec::with_capacity(4 + pkgs.len());
    step.push(venv_py.to_owned());
    step.push("-m".to_owned());
    step.push("pip".to_owned());
    step.push("install".to_owned());
    step.extend(pkgs.iter().cloned());
    step
}

fn unavailable_plan(interpreter: Option<String>, note: &str) -> InstallPlan {
    InstallPlan {
        action: EnvBootstrapAction::Unavailable,
        steps: Vec::new(),
        requires_network: false,
        interpreter,
        note: Some(note.to_owned()),
    }
}

pub fn plan_workspace_env_bootstrap(
    workspace_root: &Path,
    manager: EnvManagerKind,
    missing_packages: &[String],
    tools: &AvailableEnvTools,
) -> Result<InstallPlan, CoreError> {
    let validated_pkgs = validate_and_dedup_missing_packages(missing_packages)?;
    let canon_ws_root = canonicalize_workspace_root(workspace_root)?;
    let layout = inspect_workspace_env_layout(&canon_ws_root)?;

    let uv_bin = tools.uv.as_deref().map(format_clean_path);
    let python_bin = tools.python.as_deref().map(format_clean_path);
    let mamba_bin = tools.mamba.as_deref().map(format_clean_path);
    let conda_bin = tools.conda.as_deref().map(format_clean_path);

    if let Some(existing) = layout.existing_venv {
        let existing_py = format_clean_path(&existing.python_path);
        if validated_pkgs.is_empty() {
            return Ok(InstallPlan {
                action: EnvBootstrapAction::Reuse,
                steps: Vec::new(),
                requires_network: false,
                interpreter: Some(existing_py),
                note: None,
            });
        }
        return match manager {
            EnvManagerKind::Uv => match uv_bin.as_deref() {
                Some(uv) => Ok(InstallPlan {
                    action: EnvBootstrapAction::MissingModules,
                    steps: vec![build_uv_pip_install_step(uv, &existing_py, &validated_pkgs)],
                    requires_network: true,
                    interpreter: Some(existing_py),
                    note: None,
                }),
                None => Ok(unavailable_plan(Some(existing_py), "uv_not_found")),
            },
            EnvManagerKind::Auto => {
                let step = match uv_bin.as_deref() {
                    Some(uv) => build_uv_pip_install_step(uv, &existing_py, &validated_pkgs),
                    None => build_venv_pip_install_step(&existing_py, &validated_pkgs),
                };
                Ok(InstallPlan {
                    action: EnvBootstrapAction::MissingModules,
                    steps: vec![step],
                    requires_network: true,
                    interpreter: Some(existing_py),
                    note: None,
                })
            }
            EnvManagerKind::Venv => Ok(InstallPlan {
                action: EnvBootstrapAction::MissingModules,
                steps: vec![build_venv_pip_install_step(&existing_py, &validated_pkgs)],
                requires_network: true,
                interpreter: Some(existing_py),
                note: None,
            }),
            EnvManagerKind::Conda => {
                if mamba_bin.is_none() && conda_bin.is_none() {
                    return Ok(unavailable_plan(Some(existing_py), "conda_not_found"));
                }
                Ok(InstallPlan {
                    action: EnvBootstrapAction::MissingModules,
                    steps: vec![build_venv_pip_install_step(&existing_py, &validated_pkgs)],
                    requires_network: true,
                    interpreter: Some(existing_py),
                    note: None,
                })
            }
        };
    }

    let venv_py = expected_venv_python_str(&canon_ws_root);
    let conda_py = expected_conda_python_str(&canon_ws_root);

    if manager == EnvManagerKind::Conda {
        let Some(conda_tool) = mamba_bin.as_deref().or(conda_bin.as_deref()) else {
            return Ok(unavailable_plan(None, "conda_not_found"));
        };
        if layout.has_environment_yml {
            let mut steps = vec![vec![
                conda_tool.to_owned(),
                "env".to_owned(),
                "create".to_owned(),
                "-f".to_owned(),
                "environment.yml".to_owned(),
                "-p".to_owned(),
                ".venv".to_owned(),
            ]];
            if !validated_pkgs.is_empty() {
                steps.push(build_venv_pip_install_step(&conda_py, &validated_pkgs));
            }
            return Ok(InstallPlan {
                action: EnvBootstrapAction::CondaCreate,
                steps,
                requires_network: true,
                interpreter: Some(conda_py),
                note: None,
            });
        }
        if !validated_pkgs.is_empty() {
            let steps = vec![
                vec![
                    conda_tool.to_owned(),
                    "create".to_owned(),
                    "-y".to_owned(),
                    "-p".to_owned(),
                    ".venv".to_owned(),
                    "python".to_owned(),
                ],
                build_venv_pip_install_step(&conda_py, &validated_pkgs),
            ];
            return Ok(InstallPlan {
                action: EnvBootstrapAction::CondaCreate,
                steps,
                requires_network: true,
                interpreter: Some(conda_py),
                note: None,
            });
        }
        return Ok(unavailable_plan(None, "environment_yml_not_found"));
    }

    if manager == EnvManagerKind::Uv && uv_bin.is_none() {
        return Ok(unavailable_plan(None, "uv_not_found"));
    }
    if manager == EnvManagerKind::Venv && python_bin.is_none() {
        return Ok(unavailable_plan(None, "python_not_found"));
    }

    let allow_uv = matches!(manager, EnvManagerKind::Auto | EnvManagerKind::Uv);
    let allow_venv = matches!(manager, EnvManagerKind::Auto | EnvManagerKind::Venv);

    if layout.has_pyproject && layout.has_uv_lock {
        if allow_uv && let Some(uv) = uv_bin.as_deref() {
            let mut steps = vec![vec![
                uv.to_owned(),
                "sync".to_owned(),
                "--frozen".to_owned(),
            ]];
            if !validated_pkgs.is_empty() {
                steps.push(build_uv_pip_install_step(uv, &venv_py, &validated_pkgs));
            }
            return Ok(InstallPlan {
                action: EnvBootstrapAction::UvSync,
                steps,
                requires_network: true,
                interpreter: Some(venv_py),
                note: None,
            });
        }
        if allow_venv && let Some(py) = python_bin.as_deref() {
            let mut steps = vec![
                vec![
                    py.to_owned(),
                    "-m".to_owned(),
                    "venv".to_owned(),
                    ".venv".to_owned(),
                ],
                vec![
                    venv_py.clone(),
                    "-m".to_owned(),
                    "pip".to_owned(),
                    "install".to_owned(),
                    "-e".to_owned(),
                    ".".to_owned(),
                ],
            ];
            if !validated_pkgs.is_empty() {
                steps.push(build_venv_pip_install_step(&venv_py, &validated_pkgs));
            }
            return Ok(InstallPlan {
                action: EnvBootstrapAction::VenvPip,
                steps,
                requires_network: true,
                interpreter: Some(venv_py),
                note: None,
            });
        }
        return Ok(unavailable_plan(None, "uv_and_python_not_found"));
    }

    if layout.has_pyproject {
        if allow_uv && let Some(uv) = uv_bin.as_deref() {
            let mut steps = vec![vec![uv.to_owned(), "sync".to_owned()]];
            if !validated_pkgs.is_empty() {
                steps.push(build_uv_pip_install_step(uv, &venv_py, &validated_pkgs));
            }
            return Ok(InstallPlan {
                action: EnvBootstrapAction::UvSync,
                steps,
                requires_network: true,
                interpreter: Some(venv_py),
                note: None,
            });
        }
        if allow_venv && let Some(py) = python_bin.as_deref() {
            let mut steps = vec![
                vec![
                    py.to_owned(),
                    "-m".to_owned(),
                    "venv".to_owned(),
                    ".venv".to_owned(),
                ],
                vec![
                    venv_py.clone(),
                    "-m".to_owned(),
                    "pip".to_owned(),
                    "install".to_owned(),
                    "-e".to_owned(),
                    ".".to_owned(),
                ],
            ];
            if !validated_pkgs.is_empty() {
                steps.push(build_venv_pip_install_step(&venv_py, &validated_pkgs));
            }
            return Ok(InstallPlan {
                action: EnvBootstrapAction::VenvPip,
                steps,
                requires_network: true,
                interpreter: Some(venv_py),
                note: None,
            });
        }
        return Ok(unavailable_plan(None, "uv_and_python_not_found"));
    }

    if layout.has_requirements {
        if allow_uv && let Some(uv) = uv_bin.as_deref() {
            let mut steps = vec![
                vec![uv.to_owned(), "venv".to_owned(), ".venv".to_owned()],
                vec![
                    uv.to_owned(),
                    "pip".to_owned(),
                    "install".to_owned(),
                    "--python".to_owned(),
                    venv_py.clone(),
                    "-r".to_owned(),
                    "requirements.txt".to_owned(),
                ],
            ];
            if !validated_pkgs.is_empty() {
                steps.push(build_uv_pip_install_step(uv, &venv_py, &validated_pkgs));
            }
            return Ok(InstallPlan {
                action: EnvBootstrapAction::UvSync,
                steps,
                requires_network: true,
                interpreter: Some(venv_py),
                note: None,
            });
        }
        if allow_venv && let Some(py) = python_bin.as_deref() {
            let mut steps = vec![
                vec![
                    py.to_owned(),
                    "-m".to_owned(),
                    "venv".to_owned(),
                    ".venv".to_owned(),
                ],
                vec![
                    venv_py.clone(),
                    "-m".to_owned(),
                    "pip".to_owned(),
                    "install".to_owned(),
                    "-r".to_owned(),
                    "requirements.txt".to_owned(),
                ],
            ];
            if !validated_pkgs.is_empty() {
                steps.push(build_venv_pip_install_step(&venv_py, &validated_pkgs));
            }
            return Ok(InstallPlan {
                action: EnvBootstrapAction::VenvPip,
                steps,
                requires_network: true,
                interpreter: Some(venv_py),
                note: None,
            });
        }
        return Ok(unavailable_plan(None, "uv_and_python_not_found"));
    }

    if layout.has_environment_yml && manager == EnvManagerKind::Auto {
        let Some(conda_tool) = mamba_bin.as_deref().or(conda_bin.as_deref()) else {
            return Ok(unavailable_plan(None, "conda_not_found"));
        };
        let mut steps = vec![vec![
            conda_tool.to_owned(),
            "env".to_owned(),
            "create".to_owned(),
            "-f".to_owned(),
            "environment.yml".to_owned(),
            "-p".to_owned(),
            ".venv".to_owned(),
        ]];
        if !validated_pkgs.is_empty() {
            steps.push(build_venv_pip_install_step(&conda_py, &validated_pkgs));
        }
        return Ok(InstallPlan {
            action: EnvBootstrapAction::CondaCreate,
            steps,
            requires_network: true,
            interpreter: Some(conda_py),
            note: None,
        });
    }

    if !validated_pkgs.is_empty() {
        if allow_uv && let Some(uv) = uv_bin.as_deref() {
            let steps = vec![
                vec![uv.to_owned(), "venv".to_owned(), ".venv".to_owned()],
                build_uv_pip_install_step(uv, &venv_py, &validated_pkgs),
            ];
            return Ok(InstallPlan {
                action: EnvBootstrapAction::MissingModules,
                steps,
                requires_network: true,
                interpreter: Some(venv_py),
                note: None,
            });
        }
        if allow_venv && let Some(py) = python_bin.as_deref() {
            let steps = vec![
                vec![
                    py.to_owned(),
                    "-m".to_owned(),
                    "venv".to_owned(),
                    ".venv".to_owned(),
                ],
                build_venv_pip_install_step(&venv_py, &validated_pkgs),
            ];
            return Ok(InstallPlan {
                action: EnvBootstrapAction::MissingModules,
                steps,
                requires_network: true,
                interpreter: Some(venv_py),
                note: None,
            });
        }
        return Ok(unavailable_plan(None, "uv_and_python_not_found"));
    }

    if layout.has_environment_yml {
        return Ok(unavailable_plan(
            None,
            "no_python_manifest_for_selected_manager",
        ));
    }

    Ok(unavailable_plan(
        None,
        "no_supported_environment_manifest_found",
    ))
}

fn append_rolling_tail(tail: &mut Vec<u8>, chunk: &[u8], cap: usize) {
    if chunk.is_empty() || cap == 0 {
        return;
    }
    if chunk.len() >= cap {
        tail.clear();
        tail.extend_from_slice(&chunk[chunk.len() - cap..]);
        return;
    }
    let total = tail.len().saturating_add(chunk.len());
    if total > cap {
        let excess = total - cap;
        tail.drain(..excess);
    }
    tail.extend_from_slice(chunk);
}

async fn read_bounded_and_drain_async<R: AsyncRead + Unpin>(
    mut pipe: R,
    limit: usize,
) -> std::io::Result<BoundedPipeOutput> {
    let cap = u64::try_from(limit).unwrap_or(u64::MAX);
    let mut captured = Vec::new();
    (&mut pipe).take(cap).read_to_end(&mut captured).await?;

    let mut tail = Vec::new();
    append_rolling_tail(&mut tail, &captured, FAILURE_TAIL_BUFFER_BYTES);

    let mut scratch = [0u8; DRAIN_SCRATCH_BYTES];
    loop {
        match pipe.read(&mut scratch).await {
            Ok(0) => break,
            Ok(n) => {
                append_rolling_tail(&mut tail, &scratch[..n], FAILURE_TAIL_BUFFER_BYTES);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }

    Ok(BoundedPipeOutput { tail })
}

async fn collect_pipe_task(
    task: Option<tokio::task::JoinHandle<std::io::Result<BoundedPipeOutput>>>,
    grace: Duration,
) -> Vec<u8> {
    let Some(mut handle) = task else {
        return Vec::new();
    };
    match tokio::time::timeout(grace, &mut handle).await {
        Ok(Ok(Ok(output))) => output.tail,
        Ok(Ok(Err(_))) | Ok(Err(_)) => Vec::new(),
        Err(_) => {
            handle.abort();
            let _ = handle.await;
            Vec::new()
        }
    }
}

async fn kill_and_reap_async_child(child: &mut tokio::process::Child, fallback_pid: Option<u32>) {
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
        tokio::time::sleep(Duration::from_millis(100)).await;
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
            .creation_flags(WINDOWS_CREATE_NO_WINDOW)
            .status()
            .await;
    }
    #[cfg(not(any(unix, windows)))]
    let _ = target_pid;

    let _ = child.kill().await;
    let _ = tokio::time::timeout(PIPE_DRAIN_GRACE, child.wait()).await;
}

fn sanitize_output_line(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut no_ansi = String::with_capacity(raw.len());
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == 0x1b && idx + 1 < bytes.len() && bytes[idx + 1] == b'[' {
            idx += 2;
            while idx < bytes.len() && !(0x40..=0x7e).contains(&bytes[idx]) {
                idx += 1;
            }
            if idx < bytes.len() {
                idx += 1;
            }
            continue;
        }
        if let Some(ch) = raw[idx..].chars().next() {
            if ch == '\t' {
                no_ansi.push(' ');
            } else if !ch.is_control() {
                no_ansi.push(ch);
            }
            idx += ch.len_utf8();
        } else {
            break;
        }
    }
    no_ansi.trim_end().to_owned()
}

fn collect_sanitized_tail_lines(stream_bytes: &[u8], max_lines: usize) -> Vec<String> {
    if stream_bytes.is_empty() || max_lines == 0 {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(stream_bytes);
    let mut lines = Vec::new();
    for raw_line in text.split('\n') {
        let cleaned = sanitize_output_line(raw_line);
        if !cleaned.is_empty() {
            lines.push(cleaned);
        }
    }
    let start = lines.len().saturating_sub(max_lines);
    lines.split_off(start)
}

fn fit_tail_lines_within_bytes(lines: &[String], max_bytes: usize) -> (String, usize) {
    if lines.is_empty() || max_bytes == 0 {
        return (String::new(), 0);
    }
    let mut selected_rev: Vec<&str> = Vec::new();
    let mut used_bytes = 0usize;
    for line in lines.iter().rev() {
        let sep_bytes = usize::from(!selected_rev.is_empty());
        let next_bytes = used_bytes
            .saturating_add(sep_bytes)
            .saturating_add(line.len());
        if next_bytes <= max_bytes {
            selected_rev.push(line.as_str());
            used_bytes = next_bytes;
        } else {
            break;
        }
    }
    if selected_rev.is_empty() {
        if let Some(last) = lines.last() {
            let clipped = truncate_utf8_bytes(last, max_bytes);
            if !clipped.is_empty() {
                return (clipped, 1);
            }
        }
        return (String::new(), 0);
    }
    selected_rev.reverse();
    let count = selected_rev.len();
    (selected_rev.join("\n"), count)
}

fn format_failure_tail(stdout_tail: &[u8], stderr_tail: &[u8], max_bytes: usize) -> String {
    if max_bytes == 0 {
        return String::new();
    }
    let stderr_lines = collect_sanitized_tail_lines(stderr_tail, FAILURE_TAIL_LINES);
    let stdout_lines = collect_sanitized_tail_lines(stdout_tail, FAILURE_TAIL_LINES);
    if stderr_lines.is_empty() {
        return fit_tail_lines_within_bytes(&stdout_lines, max_bytes).0;
    }
    let (stderr_text, stderr_count) = fit_tail_lines_within_bytes(&stderr_lines, max_bytes);
    if stdout_lines.is_empty() {
        return stderr_text;
    }
    let remaining_lines = FAILURE_TAIL_LINES.saturating_sub(stderr_count);
    let remaining_bytes = max_bytes.saturating_sub(stderr_text.len().saturating_add(1));
    if remaining_lines == 0 || remaining_bytes == 0 {
        return stderr_text;
    }
    let stdout_start = stdout_lines.len().saturating_sub(remaining_lines);
    let (stdout_text, _) =
        fit_tail_lines_within_bytes(&stdout_lines[stdout_start..], remaining_bytes);
    if stdout_text.is_empty() {
        stderr_text
    } else {
        format!("{stdout_text}\n{stderr_text}")
    }
}

async fn run_bootstrap_step(
    canon_ws_root: &Path,
    step: &[String],
    timeout: Duration,
) -> Result<(), CoreError> {
    let Some(program) = step.first() else {
        return Err(CoreError::InvalidInput(
            "bootstrap step command must not be empty".to_owned(),
        ));
    };
    if program.trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "bootstrap step executable must not be empty".to_owned(),
        ));
    }

    let step_timeout = clamp_bootstrap_timeout(timeout);

    let mut cmd = tokio::process::Command::new(program);
    cmd.args(&step[1..])
        .current_dir(canon_ws_root)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_remove("VIRTUAL_ENV")
        .env(
            "UV_PROJECT_ENVIRONMENT",
            format_clean_path(&canon_ws_root.join(".venv")),
        );
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(windows)]
    cmd.creation_flags(WINDOWS_CREATE_NO_WINDOW);

    let mut child = cmd.spawn().map_err(|err| {
        CoreError::ExecutionFailure(format!("failed to spawn bootstrap step '{program}': {err}"))
    })?;
    let os_pid = child.id();

    let stdout_task = child
        .stdout
        .take()
        .map(|pipe| tokio::spawn(read_bounded_and_drain_async(pipe, MAX_INSTALL_STDOUT_BYTES)));
    let stderr_task = child
        .stderr
        .take()
        .map(|pipe| tokio::spawn(read_bounded_and_drain_async(pipe, MAX_INSTALL_STDOUT_BYTES)));

    let wait_result = tokio::time::timeout(step_timeout, child.wait()).await;
    match wait_result {
        Ok(Ok(status)) => {
            let stdout_tail = collect_pipe_task(stdout_task, PIPE_DRAIN_GRACE).await;
            let stderr_tail = collect_pipe_task(stderr_task, PIPE_DRAIN_GRACE).await;
            if status.success() {
                return Ok(());
            }
            let code_desc = status
                .code()
                .map_or_else(|| "signal".to_owned(), |code| code.to_string());
            let header = format!("bootstrap step '{program}' failed with exit code {code_desc}");
            let tail_budget =
                MAX_FAILURE_MESSAGE_BYTES.saturating_sub(header.len().saturating_add(2));
            let tail = format_failure_tail(&stdout_tail, &stderr_tail, tail_budget);
            let msg = if tail.is_empty() {
                truncate_utf8_bytes(&header, MAX_FAILURE_MESSAGE_BYTES)
            } else {
                format!("{header}:\n{tail}")
            };
            Err(CoreError::ExecutionFailure(msg))
        }
        Ok(Err(err)) => {
            kill_and_reap_async_child(&mut child, os_pid).await;
            let _ = collect_pipe_task(stdout_task, PIPE_TIMEOUT_GRACE).await;
            let _ = collect_pipe_task(stderr_task, PIPE_TIMEOUT_GRACE).await;
            Err(CoreError::ExecutionFailure(format!(
                "bootstrap step '{program}' wait failed: {err}"
            )))
        }
        Err(_) => {
            kill_and_reap_async_child(&mut child, os_pid).await;
            let _ = collect_pipe_task(stdout_task, PIPE_TIMEOUT_GRACE).await;
            let _ = collect_pipe_task(stderr_task, PIPE_TIMEOUT_GRACE).await;
            Err(CoreError::ExecutionFailure(format!(
                "bootstrap step '{program}' timed out after {}ms",
                step_timeout.as_millis()
            )))
        }
    }
}

pub async fn execute_install_plan(
    workspace_root: &Path,
    plan: InstallPlan,
    installed_packages: Vec<String>,
    dry_run: bool,
    timeout: Duration,
) -> Result<EnvBootstrapResult, CoreError> {
    let canon_ws_root = canonicalize_workspace_root(workspace_root)?;
    let _ = inspect_workspace_env_layout(&canon_ws_root)?;

    if dry_run {
        let note = plan.note.clone();
        let interpreter = plan.interpreter.clone();
        let action = plan.action;
        return Ok(EnvBootstrapResult {
            action,
            dry_run: true,
            interpreter,
            installed_packages: Vec::new(),
            plan: Some(plan),
            log_exp_id: None,
            note,
        });
    }

    if plan.action == EnvBootstrapAction::Reuse
        || plan.action == EnvBootstrapAction::Unavailable
        || plan.steps.is_empty()
    {
        let note = plan.note.clone();
        let interpreter = plan.interpreter.clone();
        let action = plan.action;
        return Ok(EnvBootstrapResult {
            action,
            dry_run: false,
            interpreter,
            installed_packages: Vec::new(),
            plan: Some(plan),
            log_exp_id: None,
            note,
        });
    }

    let effective_timeout = clamp_bootstrap_timeout(timeout);
    let deadline = tokio::time::Instant::now().checked_add(effective_timeout);

    for step in &plan.steps {
        let _ = inspect_workspace_env_layout(&canon_ws_root)?;
        let remaining = match deadline {
            Some(limit) => {
                let rem = limit.saturating_duration_since(tokio::time::Instant::now());
                if rem.is_zero() {
                    return Err(CoreError::ExecutionFailure(format!(
                        "workspace env bootstrap timed out after {}ms",
                        effective_timeout.as_millis()
                    )));
                }
                rem
            }
            None => effective_timeout,
        };
        run_bootstrap_step(&canon_ws_root, step, remaining).await?;
    }

    let post_layout = inspect_workspace_env_layout(&canon_ws_root)?;
    let discovered_interpreter = post_layout
        .existing_venv
        .map(|loc| format_clean_path(&loc.python_path))
        .or_else(|| plan.interpreter.clone());
    let action = plan.action;
    let note = plan.note.clone();

    Ok(EnvBootstrapResult {
        action,
        dry_run: false,
        interpreter: discovered_interpreter,
        installed_packages,
        plan: Some(plan),
        log_exp_id: None,
        note,
    })
}

pub async fn execute_workspace_env_bootstrap(
    workspace_root: &Path,
    options: &EnvBootstrapOptions,
    probe: &dyn EnvToolsProbe,
) -> Result<EnvBootstrapResult, CoreError> {
    let validated_pkgs = validate_and_dedup_missing_packages(&options.missing_packages)?;
    let tools = probe.probe_tools();
    let plan =
        plan_workspace_env_bootstrap(workspace_root, options.manager, &validated_pkgs, &tools)?;
    execute_install_plan(
        workspace_root,
        plan,
        validated_pkgs,
        options.dry_run,
        options.timeout,
    )
    .await
}

fn is_bare_python_command(program: &str) -> bool {
    #[cfg(windows)]
    {
        program.eq_ignore_ascii_case("python")
            || program.eq_ignore_ascii_case("python3")
            || program.eq_ignore_ascii_case("python.exe")
            || program.eq_ignore_ascii_case("python3.exe")
    }
    #[cfg(not(windows))]
    {
        matches!(program, "python" | "python3" | "python.exe")
    }
}

fn env_key_matches(key: &str, target: &str) -> bool {
    #[cfg(windows)]
    {
        key.eq_ignore_ascii_case(target)
    }
    #[cfg(not(windows))]
    {
        key == target
    }
}

fn path_entry_equals(left: &str, right: &str) -> bool {
    #[cfg(windows)]
    {
        left.eq_ignore_ascii_case(right)
    }
    #[cfg(not(windows))]
    {
        left == right
    }
}

fn prepend_path_dir(bin_dir: &str, existing: Option<&str>) -> String {
    let Some(current) = existing.filter(|val| !val.is_empty()) else {
        return bin_dir.to_owned();
    };
    if current
        .split(PATH_LIST_SEP)
        .next()
        .is_some_and(|first| path_entry_equals(first, bin_dir))
    {
        return current.to_owned();
    }
    format!("{bin_dir}{PATH_LIST_SEP}{current}")
}

pub fn resolve_workspace_venv_command(
    workspace_root: &Path,
    env_mode: EnvMode,
    command: &[String],
    env: &BTreeMap<String, String>,
) -> Result<(Vec<String>, BTreeMap<String, String>), CoreError> {
    if env_mode == EnvMode::Inherit {
        return Ok((command.to_vec(), env.clone()));
    }

    let canon_ws_root = canonicalize_workspace_root(workspace_root)?;
    let Some(venv) = inspect_existing_venv(&canon_ws_root)? else {
        return Ok((command.to_vec(), env.clone()));
    };

    let venv_dir_str = format_clean_path(&venv.venv_dir);
    let bin_dir_str = format_clean_path(&venv.bin_dir);
    let python_str = format_clean_path(&venv.python_path);

    let mut resolved_command = command.to_vec();
    if let Some(first) = resolved_command.first_mut()
        && is_bare_python_command(first)
    {
        *first = python_str;
    }

    let mut resolved_env = env.clone();
    let existing_venv_keys: Vec<String> = resolved_env
        .keys()
        .filter(|key| env_key_matches(key, "VIRTUAL_ENV"))
        .cloned()
        .collect();
    for key in existing_venv_keys {
        resolved_env.remove(&key);
    }
    resolved_env.insert("VIRTUAL_ENV".to_owned(), venv_dir_str);

    let existing_path_keys: Vec<String> = resolved_env
        .keys()
        .filter(|key| env_key_matches(key, "PATH"))
        .cloned()
        .collect();
    let mut existing_path_value: Option<String> = None;
    for key in existing_path_keys {
        if let Some(val) = resolved_env.remove(&key)
            && existing_path_value.is_none()
        {
            existing_path_value = Some(val);
        }
    }
    let effective_existing_path = match existing_path_value {
        Some(val) => Some(val),
        None => std::env::var("PATH").ok(),
    };
    let next_path = prepend_path_dir(&bin_dir_str, effective_existing_path.as_deref());
    resolved_env.insert("PATH".to_owned(), next_path);

    Ok((resolved_command, resolved_env))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use siftrun_core::{EnvBootstrapAction, EnvManagerKind, EnvMode, ErrorCode, InstallPlan};

    use super::{
        AvailableEnvTools, EnvBootstrapOptions, EnvToolsProbe, FAILURE_TAIL_LINES,
        MAX_FAILURE_MESSAGE_BYTES, MAX_MISSING_PACKAGES, PATH_LIST_SEP, SystemEnvToolsProbe,
        VENV_BIN_SUBDIR, VENV_PYTHON_EXE, execute_install_plan, execute_workspace_env_bootstrap,
        format_clean_path, format_failure_tail, plan_workspace_env_bootstrap,
        probe_command_version, resolve_workspace_venv_command, validate_and_dedup_missing_packages,
        validate_package_name,
    };
    use crate::test_doubles::find_python_binary;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "siftrun_env_bootstrap_{tag}_{}_{seq}_{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path)?;
            Ok(Self { path })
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

    struct StaticToolsProbe {
        tools: AvailableEnvTools,
    }

    impl EnvToolsProbe for StaticToolsProbe {
        fn probe_tools(&self) -> AvailableEnvTools {
            self.tools.clone()
        }
    }

    fn create_fake_venv(workspace_root: &Path) -> Result<PathBuf, Box<dyn Error>> {
        let bin_dir = workspace_root.join(".venv").join(VENV_BIN_SUBDIR);
        std::fs::create_dir_all(&bin_dir)?;
        let python_path = bin_dir.join(VENV_PYTHON_EXE);
        std::fs::write(&python_path, b"fake-python")?;
        let canon_bin = bin_dir.canonicalize()?;
        Ok(canon_bin.join(VENV_PYTHON_EXE))
    }

    fn all_tools() -> AvailableEnvTools {
        AvailableEnvTools {
            uv: Some(PathBuf::from("uv")),
            python: Some(PathBuf::from("python3")),
            mamba: Some(PathBuf::from("mamba")),
            conda: Some(PathBuf::from("conda")),
        }
    }

    #[cfg(windows)]
    fn create_ntfs_junction(link: &Path, target: &Path) -> Result<(), Box<dyn Error>> {
        use std::os::windows::process::CommandExt as _;
        use std::process::Stdio;

        let status = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &link.to_string_lossy(),
                &target.to_string_lossy(),
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000)
            .status()?;
        if !status.success() {
            return Err(format!("mklink /J failed with status {status}").into());
        }
        Ok(())
    }

    #[test]
    fn planner_covers_all_five_project_layouts_and_manager_overrides() -> Result<(), Box<dyn Error>>
    {
        let ws_venv = TempDirGuard::new("layout_venv")?;
        let expected_venv_py = format_clean_path(&create_fake_venv(ws_venv.path())?);
        std::fs::write(ws_venv.path().join("pyproject.toml"), "[project]\nname='a'")?;
        let reuse_plan =
            plan_workspace_env_bootstrap(ws_venv.path(), EnvManagerKind::Auto, &[], &all_tools())?;
        assert_eq!(reuse_plan.action, EnvBootstrapAction::Reuse);
        assert!(reuse_plan.steps.is_empty());
        assert!(!reuse_plan.requires_network);
        assert_eq!(
            reuse_plan.interpreter.as_deref(),
            Some(expected_venv_py.as_str())
        );

        let ws_uv_lock = TempDirGuard::new("layout_uv_lock")?;
        std::fs::write(
            ws_uv_lock.path().join("pyproject.toml"),
            "[project]\nname='a'",
        )?;
        std::fs::write(ws_uv_lock.path().join("uv.lock"), "version = 1\n")?;
        let uv_frozen = plan_workspace_env_bootstrap(
            ws_uv_lock.path(),
            EnvManagerKind::Auto,
            &[],
            &all_tools(),
        )?;
        assert_eq!(uv_frozen.action, EnvBootstrapAction::UvSync);
        assert!(uv_frozen.requires_network);
        assert_eq!(uv_frozen.steps, vec![vec!["uv", "sync", "--frozen"]]);

        let uv_lock_no_uv = AvailableEnvTools {
            uv: None,
            python: Some(PathBuf::from("python3")),
            mamba: None,
            conda: None,
        };
        let fallback_venv = plan_workspace_env_bootstrap(
            ws_uv_lock.path(),
            EnvManagerKind::Auto,
            &[],
            &uv_lock_no_uv,
        )?;
        assert_eq!(fallback_venv.action, EnvBootstrapAction::VenvPip);
        assert_eq!(fallback_venv.steps.len(), 2);
        assert_eq!(
            fallback_venv.steps[0],
            vec!["python3", "-m", "venv", ".venv"]
        );
        assert_eq!(
            fallback_venv.steps[1][1..],
            ["-m", "pip", "install", "-e", "."]
        );

        let forced_venv = plan_workspace_env_bootstrap(
            ws_uv_lock.path(),
            EnvManagerKind::Venv,
            &[],
            &all_tools(),
        )?;
        assert_eq!(forced_venv.action, EnvBootstrapAction::VenvPip);

        let forced_uv_missing = plan_workspace_env_bootstrap(
            ws_uv_lock.path(),
            EnvManagerKind::Uv,
            &[],
            &uv_lock_no_uv,
        )?;
        assert_eq!(forced_uv_missing.action, EnvBootstrapAction::Unavailable);
        assert_eq!(forced_uv_missing.note.as_deref(), Some("uv_not_found"));

        let ws_pyproject = TempDirGuard::new("layout_pyproject")?;
        std::fs::write(
            ws_pyproject.path().join("pyproject.toml"),
            "[project]\nname='b'",
        )?;
        let uv_sync = plan_workspace_env_bootstrap(
            ws_pyproject.path(),
            EnvManagerKind::Auto,
            &[],
            &all_tools(),
        )?;
        assert_eq!(uv_sync.action, EnvBootstrapAction::UvSync);
        assert_eq!(uv_sync.steps, vec![vec!["uv", "sync"]]);

        let pyproject_no_tools = plan_workspace_env_bootstrap(
            ws_pyproject.path(),
            EnvManagerKind::Auto,
            &[],
            &AvailableEnvTools::default(),
        )?;
        assert_eq!(pyproject_no_tools.action, EnvBootstrapAction::Unavailable);
        assert!(pyproject_no_tools.note.is_some());

        let ws_reqs = TempDirGuard::new("layout_reqs")?;
        std::fs::write(ws_reqs.path().join("requirements.txt"), "numpy==2.0.0\n")?;
        let reqs_uv =
            plan_workspace_env_bootstrap(ws_reqs.path(), EnvManagerKind::Auto, &[], &all_tools())?;
        assert_eq!(reqs_uv.action, EnvBootstrapAction::UvSync);
        assert_eq!(reqs_uv.steps.len(), 2);
        assert_eq!(reqs_uv.steps[0], vec!["uv", "venv", ".venv"]);
        assert_eq!(reqs_uv.steps[1][0..4], ["uv", "pip", "install", "--python"]);
        assert_eq!(reqs_uv.steps[1][5..], ["-r", "requirements.txt"]);

        let reqs_pip = plan_workspace_env_bootstrap(
            ws_reqs.path(),
            EnvManagerKind::Auto,
            &[],
            &uv_lock_no_uv,
        )?;
        assert_eq!(reqs_pip.action, EnvBootstrapAction::VenvPip);
        assert_eq!(reqs_pip.steps.len(), 2);
        assert_eq!(reqs_pip.steps[0], vec!["python3", "-m", "venv", ".venv"]);
        assert_eq!(
            reqs_pip.steps[1][1..],
            ["-m", "pip", "install", "-r", "requirements.txt"]
        );

        let ws_conda = TempDirGuard::new("layout_conda")?;
        std::fs::write(ws_conda.path().join("environment.yml"), "name: demo\n")?;
        let conda_with_mamba =
            plan_workspace_env_bootstrap(ws_conda.path(), EnvManagerKind::Auto, &[], &all_tools())?;
        assert_eq!(conda_with_mamba.action, EnvBootstrapAction::CondaCreate);
        assert_eq!(
            conda_with_mamba.steps,
            vec![vec![
                "mamba",
                "env",
                "create",
                "-f",
                "environment.yml",
                "-p",
                ".venv"
            ]]
        );

        let conda_only = AvailableEnvTools {
            uv: None,
            python: None,
            mamba: None,
            conda: Some(PathBuf::from("conda")),
        };
        let conda_plan =
            plan_workspace_env_bootstrap(ws_conda.path(), EnvManagerKind::Auto, &[], &conda_only)?;
        assert_eq!(conda_plan.action, EnvBootstrapAction::CondaCreate);
        assert_eq!(conda_plan.steps[0][0], "conda");

        let conda_missing = plan_workspace_env_bootstrap(
            ws_conda.path(),
            EnvManagerKind::Auto,
            &[],
            &AvailableEnvTools::default(),
        )?;
        assert_eq!(conda_missing.action, EnvBootstrapAction::Unavailable);
        assert_eq!(conda_missing.note.as_deref(), Some("conda_not_found"));

        let ws_empty = TempDirGuard::new("layout_empty")?;
        let empty_plan =
            plan_workspace_env_bootstrap(ws_empty.path(), EnvManagerKind::Auto, &[], &all_tools())?;
        assert_eq!(empty_plan.action, EnvBootstrapAction::Unavailable);
        assert!(empty_plan.note.is_some());

        let empty_missing_pkgs = plan_workspace_env_bootstrap(
            ws_empty.path(),
            EnvManagerKind::Auto,
            &["einops".to_owned(), "numpy".to_owned()],
            &all_tools(),
        )?;
        assert_eq!(
            empty_missing_pkgs.action,
            EnvBootstrapAction::MissingModules
        );
        assert_eq!(empty_missing_pkgs.steps.len(), 2);
        assert_eq!(empty_missing_pkgs.steps[0], vec!["uv", "venv", ".venv"]);
        assert_eq!(empty_missing_pkgs.steps[1][5..], ["einops", "numpy"]);
        Ok(())
    }

    #[test]
    fn missing_packages_dedup_and_adversarial_injection_rejection() -> Result<(), Box<dyn Error>> {
        let deduped = validate_and_dedup_missing_packages(&[
            "scikit-learn".to_owned(),
            "einops".to_owned(),
            "scikit-learn".to_owned(),
            "torch_geometric".to_owned(),
            "zope.interface".to_owned(),
            "a".to_owned(),
        ])?;
        assert_eq!(
            deduped,
            vec![
                "scikit-learn",
                "einops",
                "torch_geometric",
                "zope.interface",
                "a"
            ]
        );

        let too_many: Vec<String> = (0..=MAX_MISSING_PACKAGES)
            .map(|idx| format!("pkg{idx}"))
            .collect();
        assert_eq!(
            validate_and_dedup_missing_packages(&too_many)
                .err()
                .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let overlong = "a".repeat(65);
        let adversarial = [
            "",
            overlong.as_str(),
            "--extra-index-url",
            "-e",
            "-r",
            "../evil",
            "foo..bar",
            "foo;id",
            "foo&&id",
            "foo|id",
            "http://evil",
            "https://evil.example/pkg.whl",
            "pkg name",
            "pkg\nnewline",
            "pkg\0nul",
            "-leading",
            "trailing-",
            ".dotstart",
            "dotend.",
            "pkg==1.0.0",
            "pkg$(whoami)",
            "pkg`id`",
        ];
        for bad in adversarial {
            assert_eq!(
                validate_package_name(bad).err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput),
                "expected InvalidInput for package name: {bad:?}"
            );
        }

        let ws = TempDirGuard::new("missing_pkgs_venv")?;
        let expected_py = format_clean_path(&create_fake_venv(ws.path())?);
        let uv_plan = plan_workspace_env_bootstrap(
            ws.path(),
            EnvManagerKind::Auto,
            &["einops".to_owned(), "numpy".to_owned(), "einops".to_owned()],
            &all_tools(),
        )?;
        assert_eq!(uv_plan.action, EnvBootstrapAction::MissingModules);
        assert!(uv_plan.requires_network);
        assert_eq!(
            uv_plan.steps,
            vec![vec![
                "uv",
                "pip",
                "install",
                "--python",
                expected_py.as_str(),
                "einops",
                "numpy"
            ]]
        );

        let pip_plan = plan_workspace_env_bootstrap(
            ws.path(),
            EnvManagerKind::Venv,
            &["einops".to_owned()],
            &all_tools(),
        )?;
        assert_eq!(pip_plan.action, EnvBootstrapAction::MissingModules);
        assert_eq!(
            pip_plan.steps,
            vec![vec![expected_py.as_str(), "-m", "pip", "install", "einops"]]
        );

        assert_eq!(
            plan_workspace_env_bootstrap(
                ws.path(),
                EnvManagerKind::Auto,
                &["--extra-index-url".to_owned()],
                &all_tools(),
            )
            .err()
            .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
        Ok(())
    }

    #[test]
    fn dry_run_performs_zero_writes_and_zero_subprocesses() -> Result<(), Box<dyn Error>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws = TempDirGuard::new("dry_run")?;
        std::fs::write(ws.path().join("requirements.txt"), "numpy\n")?;
        let marker = ws.path().join("must_not_be_created.txt");
        let probe = StaticToolsProbe {
            tools: AvailableEnvTools {
                uv: Some(PathBuf::from("nonexistent_sentinel_uv_binary_xyz")),
                python: None,
                mamba: None,
                conda: None,
            },
        };
        let options = EnvBootstrapOptions {
            manager: EnvManagerKind::Auto,
            dry_run: true,
            missing_packages: vec!["einops".to_owned()],
            timeout: Duration::from_secs(5),
        };

        let result = rt.block_on(execute_workspace_env_bootstrap(ws.path(), &options, &probe))?;
        assert!(result.dry_run);
        assert_eq!(result.action, EnvBootstrapAction::UvSync);
        assert!(result.installed_packages.is_empty());
        assert!(result.log_exp_id.is_none());
        let plan = result.plan.ok_or("expected InstallPlan on dry_run")?;
        assert_eq!(plan.steps.len(), 3);
        assert!(!ws.path().join(".venv").exists());
        assert!(!marker.exists());
        let entries: Vec<String> = std::fs::read_dir(ws.path())?
            .filter_map(|e| {
                e.ok()
                    .map(|entry| entry.file_name().to_string_lossy().into_owned())
            })
            .collect();
        assert_eq!(entries, vec!["requirements.txt"]);
        Ok(())
    }

    #[test]
    fn live_execute_handles_chatty_output_failure_tail_and_timeout() -> Result<(), Box<dyn Error>> {
        let Some(python_bin) = find_python_binary() else {
            return Err("python binary required for live env bootstrap tests".into());
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws = TempDirGuard::new("live_exec")?;

        let chatty_script = ws.path().join("chatty_ok.py");
        std::fs::write(
            &chatty_script,
            "import pathlib, sys\n\
             sys.stdout.write(('A' * 1024 + '\\n') * 120)\n\
             sys.stderr.write(('B' * 1024 + '\\n') * 120)\n\
             sys.stdout.flush()\n\
             sys.stderr.flush()\n\
             pathlib.Path('ok_marker.txt').write_text('done', encoding='utf-8')\n",
        )?;
        let chatty_plan = InstallPlan {
            action: EnvBootstrapAction::MissingModules,
            steps: vec![vec![
                python_bin.clone(),
                chatty_script.to_string_lossy().into_owned(),
            ]],
            requires_network: false,
            interpreter: None,
            note: None,
        };
        let chatty_result = rt.block_on(execute_install_plan(
            ws.path(),
            chatty_plan,
            vec!["einops".to_owned()],
            false,
            Duration::from_secs(15),
        ))?;
        assert!(!chatty_result.dry_run);
        assert_eq!(chatty_result.action, EnvBootstrapAction::MissingModules);
        assert_eq!(chatty_result.installed_packages, vec!["einops"]);
        assert_eq!(
            std::fs::read_to_string(ws.path().join("ok_marker.txt"))?,
            "done"
        );

        let failing_script = ws.path().join("failing_chatty.py");
        std::fs::write(
            &failing_script,
            concat!(
                "import sys\n",
                "sys.stdout.write(('NOISE_LINE_' + 'X' * 200 + '\\n') * 400)\n",
                "for i in range(1, 31):\n",
                "    sys.stderr.write(f'\\x1b[31mFAIL_TAIL_{i:02d}\\x07\\x1b[0m\\r\\n')\n",
                "sys.stdout.flush()\n",
                "sys.stderr.flush()\n",
                "sys.exit(7)\n",
            ),
        )?;
        let failing_plan = InstallPlan {
            action: EnvBootstrapAction::VenvPip,
            steps: vec![vec![
                python_bin.clone(),
                failing_script.to_string_lossy().into_owned(),
            ]],
            requires_network: true,
            interpreter: None,
            note: None,
        };
        let fail_err = rt
            .block_on(execute_install_plan(
                ws.path(),
                failing_plan,
                Vec::new(),
                false,
                Duration::from_secs(15),
            ))
            .err()
            .ok_or("expected ExecutionFailure for non-zero bootstrap script")?;
        assert_eq!(fail_err.code(), ErrorCode::ExecutionFailure);
        let fail_msg = fail_err.to_string();
        assert!(fail_msg.contains("exit code 7"));
        assert!(fail_msg.contains("FAIL_TAIL_30"));
        assert!(fail_msg.contains("FAIL_TAIL_11"));
        assert!(!fail_msg.contains("FAIL_TAIL_01"));
        assert!(!fail_msg.contains('\x1b'));
        assert!(!fail_msg.contains('\x07'));
        assert!(!fail_msg.contains('\r'));
        let tail_lines: Vec<&str> = fail_msg.lines().skip(1).collect();
        assert!(tail_lines.len() <= FAILURE_TAIL_LINES);

        let slow_script = ws.path().join("slow_sleep.py");
        std::fs::write(&slow_script, "import time\ntime.sleep(10)\n")?;
        let slow_plan = InstallPlan {
            action: EnvBootstrapAction::UvSync,
            steps: vec![vec![python_bin, slow_script.to_string_lossy().into_owned()]],
            requires_network: true,
            interpreter: None,
            note: None,
        };
        let started = Instant::now();
        let timeout_err = rt
            .block_on(execute_install_plan(
                ws.path(),
                slow_plan,
                Vec::new(),
                false,
                Duration::from_millis(250),
            ))
            .err()
            .ok_or("expected ExecutionFailure on bootstrap timeout")?;
        assert_eq!(timeout_err.code(), ErrorCode::ExecutionFailure);
        assert!(timeout_err.to_string().contains("timed out"));
        assert!(started.elapsed() < Duration::from_secs(5));

        let reuse_plan = InstallPlan {
            action: EnvBootstrapAction::Reuse,
            steps: vec![vec!["nonexistent_binary_should_not_run".to_owned()]],
            requires_network: false,
            interpreter: Some("fake_py".to_owned()),
            note: None,
        };
        let reuse_res = rt.block_on(execute_install_plan(
            ws.path(),
            reuse_plan,
            Vec::new(),
            false,
            Duration::from_secs(5),
        ))?;
        assert_eq!(reuse_res.action, EnvBootstrapAction::Reuse);
        assert!(reuse_res.installed_packages.is_empty());

        let ws_end_to_end = TempDirGuard::new("live_e2e_bootstrap")?;
        std::fs::write(
            ws_end_to_end.path().join("pyproject.toml"),
            "[project]\nname='e2e'\n",
        )?;
        std::fs::write(ws_end_to_end.path().join("uv.lock"), "version = 1\n")?;
        let fake_uv_dir = TempDirGuard::new("fake_uv_bin")?;
        #[cfg(unix)]
        let fake_uv = {
            use std::os::unix::fs::PermissionsExt as _;

            let script_path = fake_uv_dir.path().join("fake_uv.sh");
            std::fs::write(
                &script_path,
                "#!/bin/sh\nset -e\nmkdir -p .venv/bin\nprintf '#!/bin/sh\\n' > .venv/bin/python\nchmod +x .venv/bin/python\nprintf '%s\\n' \"$*\" > uv_args.txt\n",
            )?;
            let mut perms = std::fs::metadata(&script_path)?.permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&script_path, perms)?;
            script_path
        };
        #[cfg(windows)]
        let fake_uv = {
            let script_path = fake_uv_dir.path().join("fake_uv.cmd");
            std::fs::write(
                &script_path,
                "@echo off\r\nmkdir .venv\\Scripts 2>nul\r\necho fake-python> .venv\\Scripts\\python.exe\r\necho %*> uv_args.txt\r\n",
            )?;
            script_path
        };
        let e2e_probe = StaticToolsProbe {
            tools: AvailableEnvTools {
                uv: Some(fake_uv),
                python: None,
                mamba: None,
                conda: None,
            },
        };
        let e2e_res = rt.block_on(execute_workspace_env_bootstrap(
            ws_end_to_end.path(),
            &EnvBootstrapOptions {
                manager: EnvManagerKind::Auto,
                dry_run: false,
                missing_packages: Vec::new(),
                timeout: Duration::from_secs(15),
            },
            &e2e_probe,
        ))?;
        assert!(!e2e_res.dry_run);
        assert_eq!(e2e_res.action, EnvBootstrapAction::UvSync);
        let expected_e2e_py = format_clean_path(
            &ws_end_to_end
                .path()
                .join(".venv")
                .join(VENV_BIN_SUBDIR)
                .canonicalize()?
                .join(VENV_PYTHON_EXE),
        );
        assert_eq!(
            e2e_res.interpreter.as_deref(),
            Some(expected_e2e_py.as_str())
        );
        let recorded_args = std::fs::read_to_string(ws_end_to_end.path().join("uv_args.txt"))?;
        assert!(recorded_args.contains("sync"));
        assert!(recorded_args.contains("--frozen"));
        Ok(())
    }

    #[test]
    fn system_env_tools_probe_is_bounded_and_handles_missing_binary() {
        let started = Instant::now();
        let _tools = SystemEnvToolsProbe.probe_tools();
        assert!(started.elapsed() < Duration::from_secs(10));
        assert!(!probe_command_version(
            "siftrun_definitely_nonexistent_tool_binary_99999",
            Duration::from_millis(200),
        ));
        assert!(!probe_command_version(
            "siftrun_definitely_nonexistent_tool_binary_99999",
            Duration::MAX,
        ));
    }

    #[test]
    fn duration_max_does_not_panic_in_bootstrap_or_probe() -> Result<(), Box<dyn Error>> {
        let Some(python_bin) = find_python_binary() else {
            return Err("python binary required for Duration::MAX regression test".into());
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws = TempDirGuard::new("duration_max")?;
        let script = ws.path().join("quick_ok.py");
        std::fs::write(
            &script,
            "import pathlib\npathlib.Path('ok_max.txt').write_text('ok', encoding='utf-8')\n",
        )?;
        let plan = InstallPlan {
            action: EnvBootstrapAction::MissingModules,
            steps: vec![vec![
                python_bin.clone(),
                script.to_string_lossy().into_owned(),
            ]],
            requires_network: false,
            interpreter: None,
            note: None,
        };
        let res = rt.block_on(execute_install_plan(
            ws.path(),
            plan,
            vec!["einops".to_owned()],
            false,
            Duration::MAX,
        ))?;
        assert_eq!(res.action, EnvBootstrapAction::MissingModules);
        assert_eq!(std::fs::read_to_string(ws.path().join("ok_max.txt"))?, "ok");

        let ws_boot = TempDirGuard::new("duration_max_boot")?;
        let probe = StaticToolsProbe {
            tools: AvailableEnvTools {
                uv: None,
                python: Some(PathBuf::from(&python_bin)),
                mamba: None,
                conda: None,
            },
        };
        let dry_res = rt.block_on(execute_workspace_env_bootstrap(
            ws_boot.path(),
            &EnvBootstrapOptions {
                manager: EnvManagerKind::Auto,
                dry_run: true,
                missing_packages: vec!["einops".to_owned()],
                timeout: Duration::MAX,
            },
            &probe,
        ))?;
        assert!(dry_res.dry_run);
        assert!(probe_command_version(&python_bin, Duration::MAX));
        Ok(())
    }

    #[test]
    fn format_failure_tail_preserves_stderr_over_verbose_stdout() {
        let mut verbose_stdout = String::new();
        for i in 1..=15 {
            verbose_stdout.push_str(&format!("STDOUT_PROGRESS_{i:02} {}\n", "x".repeat(220)));
        }
        assert!(verbose_stdout.len() > MAX_FAILURE_MESSAGE_BYTES);
        let stderr = b"ERROR: Could not find a version that satisfies requirement bogus_pkg_404\n";
        let formatted =
            format_failure_tail(verbose_stdout.as_bytes(), stderr, MAX_FAILURE_MESSAGE_BYTES);
        assert!(formatted.len() <= MAX_FAILURE_MESSAGE_BYTES);
        assert!(formatted.lines().count() <= FAILURE_TAIL_LINES);
        assert!(
            formatted.contains(
                "ERROR: Could not find a version that satisfies requirement bogus_pkg_404"
            )
        );
        assert!(formatted.contains("STDOUT_PROGRESS_15"));
    }

    #[test]
    fn resolve_workspace_venv_command_rewrites_python_and_env_safely() -> Result<(), Box<dyn Error>>
    {
        let ws = TempDirGuard::new("resolve_venv")?;
        let base_cmd = vec!["python".to_owned(), "train.py".to_owned()];
        let mut base_env = BTreeMap::new();
        base_env.insert("CUDA_VISIBLE_DEVICES".to_owned(), "0".to_owned());

        let (no_venv_cmd, no_venv_env) = resolve_workspace_venv_command(
            ws.path(),
            EnvMode::WorkspaceVenv,
            &base_cmd,
            &base_env,
        )?;
        assert_eq!(no_venv_cmd, base_cmd);
        assert_eq!(no_venv_env, base_env);

        let expected_py = format_clean_path(&create_fake_venv(ws.path())?);
        let expected_venv = format_clean_path(&ws.path().join(".venv").canonicalize()?);
        let expected_bin = format_clean_path(
            &ws.path()
                .join(".venv")
                .join(VENV_BIN_SUBDIR)
                .canonicalize()?,
        );

        let (inherit_cmd, inherit_env) =
            resolve_workspace_venv_command(ws.path(), EnvMode::Inherit, &base_cmd, &base_env)?;
        assert_eq!(inherit_cmd, base_cmd);
        assert_eq!(inherit_env, base_env);

        for bare in ["python", "python3", "python.exe"] {
            let cmd = vec![bare.to_owned(), "-c".to_owned(), "print(1)".to_owned()];
            let mut env = base_env.clone();
            env.insert("PATH".to_owned(), "/existing/bin".to_owned());
            let (resolved_cmd, resolved_env) =
                resolve_workspace_venv_command(ws.path(), EnvMode::WorkspaceVenv, &cmd, &env)?;
            assert_eq!(resolved_cmd[0], expected_py);
            assert_eq!(resolved_cmd[1..], ["-c", "print(1)"]);
            assert_eq!(
                resolved_env.get("VIRTUAL_ENV").map(String::as_str),
                Some(expected_venv.as_str())
            );
            assert_eq!(
                resolved_env.get("PATH").map(String::as_str),
                Some(format!("{expected_bin}{PATH_LIST_SEP}/existing/bin").as_str())
            );
        }

        let non_python_cmd = vec!["pytest".to_owned(), "-q".to_owned()];
        let (resolved_non_py, resolved_non_py_env) = resolve_workspace_venv_command(
            ws.path(),
            EnvMode::WorkspaceVenv,
            &non_python_cmd,
            &base_env,
        )?;
        assert_eq!(resolved_non_py, non_python_cmd);
        assert_eq!(
            resolved_non_py_env.get("VIRTUAL_ENV").map(String::as_str),
            Some(expected_venv.as_str())
        );

        #[cfg(windows)]
        {
            let mut mixed_case_env = BTreeMap::new();
            mixed_case_env.insert("Path".to_owned(), r"C:\Tools".to_owned());
            let (_, resolved_win_env) = resolve_workspace_venv_command(
                ws.path(),
                EnvMode::WorkspaceVenv,
                &base_cmd,
                &mixed_case_env,
            )?;
            assert!(!resolved_win_env.contains_key("Path"));
            assert_eq!(
                resolved_win_env.get("PATH").map(String::as_str),
                Some(format!(r"{expected_bin};C:\Tools").as_str())
            );
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn unix_symlinks_reject_escapes_and_allow_standard_venv_python_symlink()
    -> Result<(), Box<dyn Error>> {
        use std::os::unix::fs::symlink;

        let outside = TempDirGuard::new("unix_outside")?;
        let outside_bin = outside.path().join("bin");
        std::fs::create_dir_all(&outside_bin)?;
        let outside_py = outside_bin.join("python");
        std::fs::write(&outside_py, b"#!/bin/sh\n")?;
        let outside_reqs = outside.path().join("reqs.txt");
        std::fs::write(&outside_reqs, "numpy\n")?;

        let ws_escape_venv = TempDirGuard::new("unix_escape_venv")?;
        symlink(outside.path(), ws_escape_venv.path().join(".venv"))?;
        assert_eq!(
            plan_workspace_env_bootstrap(
                ws_escape_venv.path(),
                EnvManagerKind::Auto,
                &[],
                &all_tools(),
            )
            .err()
            .map(|err| err.code()),
            Some(ErrorCode::PathTraversalDenied)
        );
        assert_eq!(
            resolve_workspace_venv_command(
                ws_escape_venv.path(),
                EnvMode::WorkspaceVenv,
                &["python".to_owned()],
                &BTreeMap::new(),
            )
            .err()
            .map(|err| err.code()),
            Some(ErrorCode::PathTraversalDenied)
        );
        let (inherit_cmd, _) = resolve_workspace_venv_command(
            ws_escape_venv.path(),
            EnvMode::Inherit,
            &["python".to_owned()],
            &BTreeMap::new(),
        )?;
        assert_eq!(inherit_cmd, vec!["python"]);

        let ws_escape_bin = TempDirGuard::new("unix_escape_bin")?;
        std::fs::create_dir_all(ws_escape_bin.path().join(".venv"))?;
        symlink(&outside_bin, ws_escape_bin.path().join(".venv").join("bin"))?;
        assert_eq!(
            resolve_workspace_venv_command(
                ws_escape_bin.path(),
                EnvMode::WorkspaceVenv,
                &["python".to_owned()],
                &BTreeMap::new(),
            )
            .err()
            .map(|err| err.code()),
            Some(ErrorCode::PathTraversalDenied)
        );

        let ws_escape_reqs = TempDirGuard::new("unix_escape_reqs")?;
        symlink(
            &outside_reqs,
            ws_escape_reqs.path().join("requirements.txt"),
        )?;
        assert_eq!(
            plan_workspace_env_bootstrap(
                ws_escape_reqs.path(),
                EnvManagerKind::Auto,
                &[],
                &all_tools(),
            )
            .err()
            .map(|err| err.code()),
            Some(ErrorCode::PathTraversalDenied)
        );

        let ws_real_venv = TempDirGuard::new("unix_real_venv_py_symlink")?;
        let real_bin = ws_real_venv.path().join(".venv").join("bin");
        std::fs::create_dir_all(&real_bin)?;
        symlink(&outside_py, real_bin.join("python"))?;
        let expected_py = format_clean_path(&real_bin.canonicalize()?.join("python"));
        let plan = plan_workspace_env_bootstrap(
            ws_real_venv.path(),
            EnvManagerKind::Auto,
            &[],
            &all_tools(),
        )?;
        assert_eq!(plan.action, EnvBootstrapAction::Reuse);
        assert_eq!(plan.interpreter.as_deref(), Some(expected_py.as_str()));
        let (resolved_cmd, _) = resolve_workspace_venv_command(
            ws_real_venv.path(),
            EnvMode::WorkspaceVenv,
            &["python".to_owned()],
            &BTreeMap::new(),
        )?;
        assert_eq!(resolved_cmd[0], expected_py);

        let ws_dangling = TempDirGuard::new("unix_dangling_py")?;
        let dangling_bin = ws_dangling.path().join(".venv").join("bin");
        std::fs::create_dir_all(&dangling_bin)?;
        symlink(
            outside.path().join("does_not_exist_python"),
            dangling_bin.join("python"),
        )?;
        assert_eq!(
            resolve_workspace_venv_command(
                ws_dangling.path(),
                EnvMode::WorkspaceVenv,
                &["python".to_owned()],
                &BTreeMap::new(),
            )
            .err()
            .map(|err| err.code()),
            Some(ErrorCode::PathTraversalDenied)
        );

        let Some(python_bin) = find_python_binary() else {
            return Err("python binary required for pre-exec symlink containment test".into());
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws_exec_escape = TempDirGuard::new("unix_exec_escape")?;
        symlink(outside.path(), ws_exec_escape.path().join(".venv"))?;
        let escape_script = ws_exec_escape.path().join("write_escape.py");
        std::fs::write(
            &escape_script,
            "import pathlib\npathlib.Path('.venv/escaped.txt').write_text('pwned', encoding='utf-8')\n",
        )?;
        let escape_plan = InstallPlan {
            action: EnvBootstrapAction::VenvPip,
            steps: vec![vec![
                python_bin,
                escape_script.to_string_lossy().into_owned(),
            ]],
            requires_network: false,
            interpreter: None,
            note: None,
        };
        let exec_err = rt
            .block_on(execute_install_plan(
                ws_exec_escape.path(),
                escape_plan,
                Vec::new(),
                false,
                Duration::from_secs(10),
            ))
            .err()
            .ok_or("expected PathTraversalDenied before subprocess spawn")?;
        assert_eq!(exec_err.code(), ErrorCode::PathTraversalDenied);
        assert!(!outside.path().join("escaped.txt").exists());
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn windows_ntfs_junctions_are_rejected_for_venv_scripts_and_requirements()
    -> Result<(), Box<dyn Error>> {
        let outside = TempDirGuard::new("win_outside")?;
        let outside_scripts = outside.path().join("Scripts");
        std::fs::create_dir_all(&outside_scripts)?;
        let outside_py = outside_scripts.join("python.exe");
        std::fs::write(&outside_py, b"fake-python")?;

        let ws_venv_junction = TempDirGuard::new("win_venv_junction")?;
        let venv_link = ws_venv_junction.path().join(".venv");
        create_ntfs_junction(&venv_link, outside.path())?;
        let plan_err = plan_workspace_env_bootstrap(
            ws_venv_junction.path(),
            EnvManagerKind::Auto,
            &[],
            &all_tools(),
        )
        .err()
        .map(|err| err.code());
        let resolve_err = resolve_workspace_venv_command(
            ws_venv_junction.path(),
            EnvMode::WorkspaceVenv,
            &["python".to_owned()],
            &BTreeMap::new(),
        )
        .err()
        .map(|err| err.code());
        let inherit_res = resolve_workspace_venv_command(
            ws_venv_junction.path(),
            EnvMode::Inherit,
            &["python".to_owned()],
            &BTreeMap::new(),
        )?;
        let _ = std::fs::remove_dir(&venv_link);
        assert_eq!(plan_err, Some(ErrorCode::PathTraversalDenied));
        assert_eq!(resolve_err, Some(ErrorCode::PathTraversalDenied));
        assert_eq!(inherit_res.0, vec!["python"]);

        let Some(python_bin) = find_python_binary() else {
            return Err("python binary required for pre-exec junction containment test".into());
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws_exec_escape = TempDirGuard::new("win_exec_escape")?;
        let exec_venv_link = ws_exec_escape.path().join(".venv");
        create_ntfs_junction(&exec_venv_link, outside.path())?;
        let escape_script = ws_exec_escape.path().join("write_escape.py");
        std::fs::write(
            &escape_script,
            "import pathlib\npathlib.Path('.venv/escaped.txt').write_text('pwned', encoding='utf-8')\n",
        )?;
        let escape_plan = InstallPlan {
            action: EnvBootstrapAction::VenvPip,
            steps: vec![vec![
                python_bin,
                escape_script.to_string_lossy().into_owned(),
            ]],
            requires_network: false,
            interpreter: None,
            note: None,
        };
        let exec_err = rt
            .block_on(execute_install_plan(
                ws_exec_escape.path(),
                escape_plan,
                Vec::new(),
                false,
                Duration::from_secs(10),
            ))
            .err()
            .map(|err| err.code());
        let _ = std::fs::remove_dir(&exec_venv_link);
        assert_eq!(exec_err, Some(ErrorCode::PathTraversalDenied));
        assert!(!outside.path().join("escaped.txt").exists());

        let ws_scripts_junction = TempDirGuard::new("win_scripts_junction")?;
        std::fs::create_dir_all(ws_scripts_junction.path().join(".venv"))?;
        let scripts_link = ws_scripts_junction.path().join(".venv").join("Scripts");
        create_ntfs_junction(&scripts_link, &outside_scripts)?;
        let scripts_err = resolve_workspace_venv_command(
            ws_scripts_junction.path(),
            EnvMode::WorkspaceVenv,
            &["python".to_owned()],
            &BTreeMap::new(),
        )
        .err()
        .map(|err| err.code());
        let _ = std::fs::remove_dir(&scripts_link);
        assert_eq!(scripts_err, Some(ErrorCode::PathTraversalDenied));

        let ws_py_reparse = TempDirGuard::new("win_py_reparse")?;
        let real_scripts = ws_py_reparse.path().join(".venv").join("Scripts");
        std::fs::create_dir_all(&real_scripts)?;
        let py_junction = real_scripts.join("python.exe");
        create_ntfs_junction(&py_junction, outside.path())?;
        let py_plan_err = plan_workspace_env_bootstrap(
            ws_py_reparse.path(),
            EnvManagerKind::Auto,
            &[],
            &all_tools(),
        )
        .err()
        .map(|err| err.code());
        let py_resolve_err = resolve_workspace_venv_command(
            ws_py_reparse.path(),
            EnvMode::WorkspaceVenv,
            &["python".to_owned()],
            &BTreeMap::new(),
        )
        .err()
        .map(|err| err.code());
        let _ = std::fs::remove_dir(&py_junction);
        assert_eq!(py_plan_err, Some(ErrorCode::PathTraversalDenied));
        assert_eq!(py_resolve_err, Some(ErrorCode::PathTraversalDenied));

        if std::os::windows::fs::symlink_file(&outside_py, &py_junction).is_ok() {
            let sym_plan_err = plan_workspace_env_bootstrap(
                ws_py_reparse.path(),
                EnvManagerKind::Auto,
                &[],
                &all_tools(),
            )
            .err()
            .map(|err| err.code());
            let sym_resolve_err = resolve_workspace_venv_command(
                ws_py_reparse.path(),
                EnvMode::WorkspaceVenv,
                &["python".to_owned()],
                &BTreeMap::new(),
            )
            .err()
            .map(|err| err.code());
            let _ = std::fs::remove_file(&py_junction);
            assert_eq!(sym_plan_err, Some(ErrorCode::PathTraversalDenied));
            assert_eq!(sym_resolve_err, Some(ErrorCode::PathTraversalDenied));
        }

        let conda_py_junction = ws_py_reparse.path().join(".venv").join("python.exe");
        create_ntfs_junction(&conda_py_junction, outside.path())?;
        let conda_py_err = resolve_workspace_venv_command(
            ws_py_reparse.path(),
            EnvMode::WorkspaceVenv,
            &["python".to_owned()],
            &BTreeMap::new(),
        )
        .err()
        .map(|err| err.code());
        let _ = std::fs::remove_dir(&conda_py_junction);
        assert_eq!(conda_py_err, Some(ErrorCode::PathTraversalDenied));

        std::fs::write(&py_junction, b"regular-pe-python")?;
        let normal_plan = plan_workspace_env_bootstrap(
            ws_py_reparse.path(),
            EnvManagerKind::Auto,
            &[],
            &all_tools(),
        )?;
        assert_eq!(normal_plan.action, EnvBootstrapAction::Reuse);
        let (normal_cmd, _) = resolve_workspace_venv_command(
            ws_py_reparse.path(),
            EnvMode::WorkspaceVenv,
            &["python".to_owned()],
            &BTreeMap::new(),
        )?;
        assert_eq!(
            normal_cmd[0],
            format_clean_path(&real_scripts.canonicalize()?.join("python.exe"))
        );

        let ws_reqs_reparse = TempDirGuard::new("win_reqs_reparse")?;
        let reqs_link = ws_reqs_reparse.path().join("requirements.txt");
        create_ntfs_junction(&reqs_link, outside.path())?;
        let reqs_err = plan_workspace_env_bootstrap(
            ws_reqs_reparse.path(),
            EnvManagerKind::Auto,
            &[],
            &all_tools(),
        )
        .err()
        .map(|err| err.code());
        let _ = std::fs::remove_dir(&reqs_link);
        assert_eq!(reqs_err, Some(ErrorCode::PathTraversalDenied));
        Ok(())
    }
}
