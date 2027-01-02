use std::collections::BTreeMap;
use std::future::{Future, poll_fn};
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use siftrun_core::{
    CancelToken, CommandExecutor, CoreError, ExecOutcome, ExecRequest, ExecTargetKind,
    ExecTargetSpec, ExecTermination, LogStream, LogStreamSink, MAX_TIMEOUT_SECS,
    SlurmProfileConfig, validate_env_map, validate_relative_path, validate_timeout_secs,
};

use crate::local::CancelWatch;
use crate::posix::{is_valid_posix_env_key, posix_shell_quote, validate_remote_program};

pub const MAX_SLURM_RPC_BYTES: usize = 65_536;
pub const DEFAULT_SLURM_RPC_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_SLURM_CANCEL_TIMEOUT: Duration = Duration::from_secs(15);
pub const DEFAULT_SLURM_POLL_INITIAL: Duration = Duration::from_secs(2);
pub const DEFAULT_SLURM_POLL_MAX: Duration = Duration::from_secs(5);
pub const DEFAULT_SLURM_LOG_CHUNK_BYTES: usize = 32_768;

const SLURM_ARTIFACTS_REL_DIR: &str = ".siftrun/slurm";
const MAX_DRAIN_CHUNKS_PER_POLL: usize = 16;
const MAX_DRAIN_CHUNKS_ON_ABORT: usize = 4;
const MAX_CONSECUTIVE_SQUEUE_ERRORS: u32 = 3;
const FINAL_DRAIN_CAP_TIMEOUT: Duration = Duration::from_secs(5);
const SACCT_RETRY_CAP_DELAY: Duration = Duration::from_millis(50);
const MAX_BOUNDED_DURATION: Duration = Duration::from_secs(MAX_TIMEOUT_SECS);

const FORBIDDEN_EXECUTOR_SBATCH_LONG_FLAGS: &[&str] = &["--output", "--error"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteCmdOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stdout_bytes: Vec<u8>,
    pub stderr: String,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
}

impl RemoteCmdOutput {
    pub fn from_raw_bytes(
        exit_code: i32,
        stdout_bytes: Vec<u8>,
        stderr_bytes: Vec<u8>,
        stdout_truncated: bool,
        stderr_truncated: bool,
    ) -> Self {
        let stdout = String::from_utf8_lossy(&stdout_bytes).into_owned();
        let stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
        Self {
            exit_code,
            stdout,
            stdout_bytes,
            stderr,
            stdout_truncated,
            stderr_truncated,
        }
    }

    pub fn raw_stdout(&self) -> &[u8] {
        if self.stdout_bytes.is_empty() && !self.stdout.is_empty() {
            self.stdout.as_bytes()
        } else {
            &self.stdout_bytes
        }
    }
}

pub trait SlurmCommandRunner: Send + Sync {
    fn run_remote<'a>(
        &'a self,
        profile: &'a SlurmProfileConfig,
        command: &'a str,
        timeout: Duration,
        cancel: &'a CancelToken,
    ) -> Pin<Box<dyn Future<Output = Result<RemoteCmdOutput, CoreError>> + Send + 'a>>;
}

impl<R: SlurmCommandRunner + ?Sized> SlurmCommandRunner for Arc<R> {
    fn run_remote<'a>(
        &'a self,
        profile: &'a SlurmProfileConfig,
        command: &'a str,
        timeout: Duration,
        cancel: &'a CancelToken,
    ) -> Pin<Box<dyn Future<Output = Result<RemoteCmdOutput, CoreError>> + Send + 'a>> {
        (**self).run_remote(profile, command, timeout, cancel)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlurmJobState {
    Pending,
    Running,
    Completing,
    Completed,
    Failed,
    Cancelled,
    Timeout,
    OutOfMemory,
    NodeFail,
    Preempted,
    BootFail,
    Deadline,
    Other(String),
}

impl SlurmJobState {
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed
                | Self::Failed
                | Self::Cancelled
                | Self::Timeout
                | Self::OutOfMemory
                | Self::NodeFail
                | Self::Preempted
                | Self::BootFail
                | Self::Deadline
        )
    }

    pub fn as_slurm_str(&self) -> &str {
        match self {
            Self::Pending => "PENDING",
            Self::Running => "RUNNING",
            Self::Completing => "COMPLETING",
            Self::Completed => "COMPLETED",
            Self::Failed => "FAILED",
            Self::Cancelled => "CANCELLED",
            Self::Timeout => "TIMEOUT",
            Self::OutOfMemory => "OUT_OF_MEMORY",
            Self::NodeFail => "NODE_FAIL",
            Self::Preempted => "PREEMPTED",
            Self::BootFail => "BOOT_FAIL",
            Self::Deadline => "DEADLINE",
            Self::Other(raw) => raw.as_str(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlurmSacctResult {
    pub job_id: String,
    pub state: String,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
}

fn validate_slurm_exp_id(exp_id: &str) -> Result<&str, CoreError> {
    if exp_id.is_empty() {
        return Err(CoreError::InvalidInput(
            "slurm exp_id must not be empty".to_owned(),
        ));
    }
    if exp_id.contains("..") || exp_id.contains('/') || exp_id.contains('\\') {
        return Err(CoreError::PathTraversalDenied(
            "slurm exp_id contains forbidden path sequence".to_owned(),
        ));
    }
    if !exp_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(CoreError::InvalidInput(
            "slurm exp_id must contain only ASCII alphanumeric, '-', or '_'".to_owned(),
        ));
    }
    Ok(exp_id)
}

fn validate_numeric_job_id(job_id: &str) -> Result<&str, CoreError> {
    if job_id.is_empty()
        || !job_id.bytes().all(|b| b.is_ascii_digit())
        || job_id.bytes().all(|b| b == b'0')
    {
        return Err(CoreError::InvalidInput(format!(
            "invalid numeric slurm job id: '{job_id}'"
        )));
    }
    Ok(job_id)
}

fn join_remote_path(base_dir: &str, rel: &str) -> Result<String, CoreError> {
    let base = base_dir.trim();
    if base.is_empty() || base.contains('\0') || base.chars().any(char::is_control) {
        return Err(CoreError::InvalidInput(
            "remote_workdir must be a non-empty valid path".to_owned(),
        ));
    }
    let norm = validate_relative_path(rel)?;
    if norm == "." {
        return Ok(base.to_owned());
    }
    if norm.chars().any(char::is_control) {
        return Err(CoreError::InvalidInput(format!(
            "relative remote path contains control characters: '{rel}'"
        )));
    }
    if base == "/" {
        Ok(format!("/{norm}"))
    } else {
        Ok(format!("{}/{}", base.trim_end_matches('/'), norm))
    }
}

pub fn build_sbatch_script(
    workdir: &str,
    cwd_rel: &str,
    env: &BTreeMap<String, String>,
    argv: &[String],
) -> Result<String, CoreError> {
    let base_dir = workdir.trim();
    if base_dir.is_empty() || base_dir.contains('\0') || base_dir.chars().any(char::is_control) {
        return Err(CoreError::InvalidInput(
            "slurm workdir must not be empty or contain control characters".to_owned(),
        ));
    }
    if argv.is_empty() || argv[0].trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "command must contain a non-empty executable".to_owned(),
        ));
    }

    let normalized_cwd = validate_relative_path(cwd_rel)?;
    validate_remote_program(&normalized_cwd, &argv[0])?;
    validate_env_map(env)?;

    let effective_dir = join_remote_path(base_dir, &normalized_cwd)?;

    let mut script = String::from("#!/usr/bin/env bash\nset -euo pipefail\ncd -- ");
    script.push_str(&posix_shell_quote(&effective_dir)?);

    if !env.is_empty() {
        script.push_str(" && export");
        for (key, value) in env {
            if !is_valid_posix_env_key(key) {
                return Err(CoreError::InvalidInput(format!(
                    "invalid POSIX environment variable key: {key}"
                )));
            }
            script.push(' ');
            script.push_str(key);
            script.push('=');
            script.push_str(&posix_shell_quote(value)?);
        }
    }

    script.push_str(" && exec --");
    for arg in argv {
        script.push(' ');
        script.push_str(&posix_shell_quote(arg)?);
    }
    script.push('\n');
    Ok(script)
}

fn validate_executor_sbatch_arg(arg: &str) -> Result<(), CoreError> {
    if arg.starts_with('-') && !arg.starts_with("--") {
        let cluster = &arg[1..];
        if cluster.contains('o') || cluster.contains('e') {
            return Err(CoreError::InvalidInput(format!(
                "slurm extra_sbatch_args forbids output/error override '{arg}'"
            )));
        }
    }
    let lower = arg.to_ascii_lowercase();
    if lower.starts_with("--") {
        let flag_name = lower
            .split_once('=')
            .map_or(lower.as_str(), |(name, _)| name);
        if flag_name.len() >= 3
            && FORBIDDEN_EXECUTOR_SBATCH_LONG_FLAGS
                .iter()
                .any(|forbidden| forbidden.starts_with(flag_name))
        {
            return Err(CoreError::InvalidInput(format!(
                "slurm extra_sbatch_args forbids output/error override '{arg}'"
            )));
        }
    }
    Ok(())
}

pub fn build_sbatch_command(
    profile: &SlurmProfileConfig,
    spec_gpus: Option<u32>,
    spec_time_mins: Option<u32>,
    exp_id: &str,
    script_rel: &str,
    log_rel: &str,
    err_rel: &str,
) -> Result<String, CoreError> {
    profile.validate("slurm")?;
    for extra in &profile.extra_sbatch_args {
        validate_executor_sbatch_arg(extra)?;
    }
    let sanitized_exp_id = validate_slurm_exp_id(exp_id)?;

    if spec_gpus == Some(0) {
        return Err(CoreError::InvalidInput(
            "slurm gpus must be greater than zero".to_owned(),
        ));
    }
    if spec_time_mins == Some(0) {
        return Err(CoreError::InvalidInput(
            "slurm time_limit_mins must be greater than zero".to_owned(),
        ));
    }

    let script_norm = validate_relative_path(script_rel)?;
    let log_norm = validate_relative_path(log_rel)?;
    let err_norm = validate_relative_path(err_rel)?;
    if script_norm == "." || log_norm == "." || err_norm == "." {
        return Err(CoreError::InvalidInput(
            "slurm script, log, and error paths must reference files".to_owned(),
        ));
    }

    let script_path = join_remote_path(&profile.ssh.remote_workdir, &script_norm)?;
    let log_path = join_remote_path(&profile.ssh.remote_workdir, &log_norm)?;
    let err_path = join_remote_path(&profile.ssh.remote_workdir, &err_norm)?;

    let mut tokens: Vec<String> = Vec::with_capacity(16 + profile.extra_sbatch_args.len());
    tokens.push("sbatch".to_owned());
    tokens.push("--parsable".to_owned());
    tokens.push(format!(
        "--job-name={}",
        posix_shell_quote(&format!("siftrun-{sanitized_exp_id}"))?
    ));
    tokens.push(format!("--output={}", posix_shell_quote(&log_path)?));
    tokens.push(format!("--error={}", posix_shell_quote(&err_path)?));

    if let Some(partition) = &profile.partition {
        tokens.push("--partition".to_owned());
        tokens.push(posix_shell_quote(partition)?);
    }
    if let Some(qos) = &profile.qos {
        tokens.push("--qos".to_owned());
        tokens.push(posix_shell_quote(qos)?);
    }
    if let Some(account) = &profile.account {
        tokens.push("--account".to_owned());
        tokens.push(posix_shell_quote(account)?);
    }
    if let Some(gpus) = spec_gpus {
        tokens.push(posix_shell_quote(&format!("--gres=gpu:{gpus}"))?);
    }
    if let Some(time_mins) = spec_time_mins.or(profile.default_time_limit_mins) {
        tokens.push(posix_shell_quote(&format!("--time={time_mins}"))?);
    }
    for extra in &profile.extra_sbatch_args {
        tokens.push(posix_shell_quote(extra)?);
    }
    tokens.push(posix_shell_quote(&script_path)?);

    Ok(tokens.join(" "))
}

pub fn build_atomic_write_script_command(
    slurm_dir: &str,
    script_path: &str,
    script_content: &str,
) -> Result<String, CoreError> {
    if slurm_dir.trim().is_empty()
        || slurm_dir.contains('\0')
        || script_path.trim().is_empty()
        || script_path.contains('\0')
    {
        return Err(CoreError::InvalidInput(
            "slurm script paths must not be empty or contain NUL bytes".to_owned(),
        ));
    }
    let tmp_path = format!("{script_path}.tmp");
    Ok(format!(
        "mkdir -p -- {} && umask 077 && printf '%s' {} > {} && chmod 700 -- {} && mv -f -- {} {}",
        posix_shell_quote(slurm_dir)?,
        posix_shell_quote(script_content)?,
        posix_shell_quote(&tmp_path)?,
        posix_shell_quote(&tmp_path)?,
        posix_shell_quote(&tmp_path)?,
        posix_shell_quote(script_path)?,
    ))
}

pub fn build_write_jobid_command(jobid_path: &str, job_id: &str) -> Result<String, CoreError> {
    let valid_id = validate_numeric_job_id(job_id)?;
    if jobid_path.trim().is_empty() || jobid_path.contains('\0') {
        return Err(CoreError::InvalidInput(
            "slurm jobid path must not be empty or contain NUL bytes".to_owned(),
        ));
    }
    let tmp_path = format!("{jobid_path}.tmp");
    Ok(format!(
        "printf '%s\\n' {} > {} && mv -f -- {} {}",
        posix_shell_quote(valid_id)?,
        posix_shell_quote(&tmp_path)?,
        posix_shell_quote(&tmp_path)?,
        posix_shell_quote(jobid_path)?,
    ))
}

fn is_valid_slurm_cluster_name(cluster: &str) -> bool {
    !cluster.is_empty()
        && !cluster.starts_with('-')
        && cluster
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

pub fn parse_sbatch_job_id(stdout: &str) -> Result<String, CoreError> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Err(CoreError::ExecutionFailure(
            "sbatch returned empty job id".to_owned(),
        ));
    }
    if trimmed.contains('\n') || trimmed.contains('\r') {
        return Err(CoreError::ExecutionFailure(format!(
            "sbatch returned multiline output instead of single job id: {trimmed}"
        )));
    }
    let raw_id = match trimmed.split_once(';') {
        Some((id, cluster)) => {
            if !is_valid_slurm_cluster_name(cluster) {
                return Err(CoreError::ExecutionFailure(format!(
                    "sbatch returned invalid cluster suffix: {trimmed}"
                )));
            }
            id
        }
        None => trimmed,
    };
    if raw_id.is_empty() || !raw_id.bytes().all(|b| b.is_ascii_digit()) {
        return Err(CoreError::ExecutionFailure(format!(
            "sbatch returned non-numeric job id: {trimmed}"
        )));
    }
    if raw_id.bytes().all(|b| b == b'0') {
        return Err(CoreError::ExecutionFailure(format!(
            "sbatch returned zero job id: {trimmed}"
        )));
    }
    Ok(raw_id.to_owned())
}

pub fn build_tail_chunk_command(
    path: &str,
    byte_offset: u64,
    max_bytes: usize,
) -> Result<String, CoreError> {
    if path.trim().is_empty()
        || path.starts_with('-')
        || path.contains('\0')
        || path.chars().any(char::is_control)
    {
        return Err(CoreError::InvalidInput(format!(
            "invalid remote log path for tail: '{path}'"
        )));
    }
    if max_bytes == 0 || max_bytes > MAX_SLURM_RPC_BYTES {
        return Err(CoreError::InvalidInput(format!(
            "tail max_bytes {max_bytes} must be within 1..={MAX_SLURM_RPC_BYTES}"
        )));
    }
    let start_byte = byte_offset.saturating_add(1);
    let quoted_path = posix_shell_quote(path)?;
    Ok(format!(
        "tail -c +{start_byte} {quoted_path} 2>/dev/null | head -c {max_bytes}"
    ))
}

pub fn build_squeue_command(job_id: &str) -> Result<String, CoreError> {
    let valid_id = validate_numeric_job_id(job_id)?;
    Ok(format!("squeue -h -j {valid_id} -o %T"))
}

pub fn build_sacct_command(job_id: &str) -> Result<String, CoreError> {
    let valid_id = validate_numeric_job_id(job_id)?;
    Ok(format!(
        "sacct -j {valid_id} --format=JobIDRaw,State,ExitCode -n -P"
    ))
}

pub fn build_scancel_command(job_id: &str) -> Result<String, CoreError> {
    let valid_id = validate_numeric_job_id(job_id)?;
    Ok(format!("scancel {valid_id}"))
}

pub fn parse_squeue_state(stdout: &str) -> Option<SlurmJobState> {
    let line = stdout.lines().map(str::trim).find(|ln| !ln.is_empty())?;
    let primary = line
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_end_matches('+')
        .to_ascii_uppercase();
    if primary.is_empty() {
        return None;
    }
    let state = match primary.as_str() {
        "PENDING" | "PD" | "CONFIGURING" | "CF" | "REQUEUED" | "RQ" | "RESIZING" | "RS"
        | "SUSPENDED" | "S" => SlurmJobState::Pending,
        "RUNNING" | "R" => SlurmJobState::Running,
        "COMPLETING" | "CG" => SlurmJobState::Completing,
        "COMPLETED" | "CD" => SlurmJobState::Completed,
        "FAILED" | "F" => SlurmJobState::Failed,
        "CANCELLED" | "CA" => SlurmJobState::Cancelled,
        "TIMEOUT" | "TO" => SlurmJobState::Timeout,
        "OUT_OF_MEMORY" | "OOM" => SlurmJobState::OutOfMemory,
        "NODE_FAIL" | "NF" => SlurmJobState::NodeFail,
        "PREEMPTED" | "PR" => SlurmJobState::Preempted,
        "BOOT_FAIL" | "BF" => SlurmJobState::BootFail,
        "DEADLINE" | "DL" => SlurmJobState::Deadline,
        other if other.starts_with("CANCELLED") => SlurmJobState::Cancelled,
        _ => SlurmJobState::Other(primary),
    };
    Some(state)
}

fn parse_sacct_exit_code(raw: &str) -> (Option<i32>, Option<i32>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (None, None);
    }
    if let Some((exit_str, sig_str)) = trimmed.split_once(':') {
        let code = exit_str.trim().parse::<i32>().ok();
        let signal = sig_str.trim().parse::<i32>().ok().filter(|&s| s > 0);
        let effective_code = match (code, signal) {
            (Some(0), Some(sig)) => Some(128i32.saturating_add(sig)),
            (Some(c), _) => Some(c),
            (None, Some(sig)) => Some(128i32.saturating_add(sig)),
            (None, None) => None,
        };
        (effective_code, signal)
    } else {
        (trimmed.parse::<i32>().ok(), None)
    }
}

pub fn parse_sacct_result(stdout: &str, job_id: &str) -> Option<SlurmSacctResult> {
    let expected_id = job_id.trim();
    if expected_id.is_empty() {
        return None;
    }
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut fields = line.split('|');
        let Some(row_id) = fields.next().map(str::trim) else {
            continue;
        };
        if row_id != expected_id {
            continue;
        }
        let Some(raw_state) = fields.next().map(str::trim) else {
            continue;
        };
        if raw_state.is_empty() {
            continue;
        }
        let raw_exit = fields.next().unwrap_or("");
        let (exit_code, signal) = parse_sacct_exit_code(raw_exit);
        return Some(SlurmSacctResult {
            job_id: row_id.to_owned(),
            state: raw_state.to_owned(),
            exit_code,
            signal,
        });
    }
    None
}

pub fn map_slurm_state_to_outcome(
    state: &str,
    exit_code: Option<i32>,
) -> (ExecTermination, Option<i32>) {
    let primary = state
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_end_matches('+')
        .to_ascii_uppercase();
    match primary.as_str() {
        "COMPLETED" | "CD" => (ExecTermination::Completed, Some(exit_code.unwrap_or(0))),
        "TIMEOUT" | "TO" => (ExecTermination::TimedOut, None),
        "CANCELLED" | "CA" => (ExecTermination::Cancelled, None),
        other if other.starts_with("CANCELLED") => (ExecTermination::Cancelled, None),
        "OUT_OF_MEMORY" | "OOM" => (
            ExecTermination::Completed,
            Some(exit_code.filter(|&c| c != 0).unwrap_or(137)),
        ),
        "FAILED" | "F" | "NODE_FAIL" | "NF" | "PREEMPTED" | "PR" | "BOOT_FAIL" | "BF"
        | "DEADLINE" | "DL" => (
            ExecTermination::Completed,
            Some(exit_code.filter(|&c| c != 0).unwrap_or(1)),
        ),
        _ => (
            ExecTermination::Completed,
            Some(exit_code.filter(|&c| c != 0).unwrap_or(1)),
        ),
    }
}

pub struct SlurmExecutor<R: SlurmCommandRunner> {
    profiles: BTreeMap<String, SlurmProfileConfig>,
    runner: R,
    poll_initial: Duration,
    poll_max: Duration,
    rpc_timeout: Duration,
    cancel_timeout: Duration,
    log_chunk_bytes: usize,
}

impl<R: SlurmCommandRunner> SlurmExecutor<R> {
    pub fn new(profiles: BTreeMap<String, SlurmProfileConfig>, runner: R) -> Self {
        Self {
            profiles,
            runner,
            poll_initial: DEFAULT_SLURM_POLL_INITIAL,
            poll_max: DEFAULT_SLURM_POLL_MAX,
            rpc_timeout: DEFAULT_SLURM_RPC_TIMEOUT,
            cancel_timeout: DEFAULT_SLURM_CANCEL_TIMEOUT,
            log_chunk_bytes: DEFAULT_SLURM_LOG_CHUNK_BYTES,
        }
    }

    pub fn with_poll_intervals(mut self, initial: Duration, max: Duration) -> Self {
        let clamped_initial = initial.clamp(Duration::from_millis(1), MAX_BOUNDED_DURATION);
        let clamped_max = max.clamp(clamped_initial, MAX_BOUNDED_DURATION);
        self.poll_initial = clamped_initial;
        self.poll_max = clamped_max;
        self
    }

    pub fn with_rpc_timeout(mut self, timeout: Duration) -> Self {
        self.rpc_timeout = timeout.clamp(Duration::from_millis(1), MAX_BOUNDED_DURATION);
        self
    }

    pub fn with_cancel_timeout(mut self, timeout: Duration) -> Self {
        self.cancel_timeout = timeout.clamp(Duration::from_millis(1), MAX_BOUNDED_DURATION);
        self
    }

    pub fn with_log_chunk_bytes(mut self, chunk_bytes: usize) -> Self {
        self.log_chunk_bytes = chunk_bytes.clamp(1, MAX_SLURM_RPC_BYTES);
        self
    }

    pub fn profile(&self, name: &str) -> Option<&SlurmProfileConfig> {
        self.profiles.get(name)
    }
}

#[cfg(feature = "ssh")]
impl SlurmExecutor<crate::ssh::SshRemoteCommandRunner> {
    pub fn new_ssh(
        profiles: BTreeMap<String, SlurmProfileConfig>,
        verifier: Arc<dyn crate::ssh::HostKeyVerifier>,
    ) -> Self {
        Self::new(
            profiles,
            crate::ssh::SshRemoteCommandRunner::with_verifier(verifier),
        )
    }

    pub fn new_ssh_default(profiles: BTreeMap<String, SlurmProfileConfig>) -> Self {
        Self::new(profiles, crate::ssh::SshRemoteCommandRunner::new())
    }
}

enum PollSleepOutcome {
    Elapsed,
    Cancelled,
    TimedOut,
}

fn bounded_tokio_deadline(
    now: tokio::time::Instant,
    duration: Duration,
    fallback: Duration,
) -> tokio::time::Instant {
    let clamped = duration.min(MAX_BOUNDED_DURATION);
    now.checked_add(clamped)
        .or_else(|| now.checked_add(fallback))
        .unwrap_or(now)
}

async fn sleep_poll_interval(
    interval: Duration,
    cancel_watch: &mut CancelWatch,
    total_deadline: tokio::time::Instant,
) -> PollSleepOutcome {
    let now = tokio::time::Instant::now();
    if now >= total_deadline {
        return PollSleepOutcome::TimedOut;
    }
    let wake_at = now
        .checked_add(interval.min(MAX_BOUNDED_DURATION))
        .map_or(total_deadline, |candidate| {
            std::cmp::min(candidate, total_deadline)
        });
    let mut sleep_fut = pin!(tokio::time::sleep_until(wake_at));

    poll_fn(|cx| {
        if cancel_watch.poll_cancelled(cx).is_ready() {
            return Poll::Ready(PollSleepOutcome::Cancelled);
        }
        if sleep_fut.as_mut().poll(cx).is_ready() {
            if tokio::time::Instant::now() >= total_deadline {
                return Poll::Ready(PollSleepOutcome::TimedOut);
            }
            return Poll::Ready(PollSleepOutcome::Elapsed);
        }
        Poll::Pending
    })
    .await
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn sanitize_snippet(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

struct LogDrainContext<'a, R: SlurmCommandRunner> {
    runner: &'a R,
    profile: &'a SlurmProfileConfig,
    log_path: &'a str,
    err_path: &'a str,
    chunk_bytes: usize,
    sink: &'a Arc<dyn LogStreamSink>,
}

struct LogDrainOffsets {
    stdout: u64,
    stderr: u64,
}

async fn drain_remote_log_stream<R: SlurmCommandRunner>(
    ctx: &LogDrainContext<'_, R>,
    remote_path: &str,
    offset: &mut u64,
    stream: LogStream,
    rpc_timeout: Duration,
    cancel: &CancelToken,
    max_chunks: usize,
) {
    for _ in 0..max_chunks {
        if cancel.is_cancelled() {
            break;
        }
        let Ok(cmd) = build_tail_chunk_command(remote_path, *offset, ctx.chunk_bytes) else {
            break;
        };
        let Ok(output) = ctx
            .runner
            .run_remote(ctx.profile, &cmd, rpc_timeout, cancel)
            .await
        else {
            break;
        };
        let bytes = output.raw_stdout();
        if bytes.is_empty() {
            break;
        }
        *offset = offset.saturating_add(bytes.len() as u64);
        ctx.sink.on_chunk(stream, bytes);
        if bytes.len() < ctx.chunk_bytes {
            break;
        }
    }
}

async fn drain_both_remote_logs<R: SlurmCommandRunner>(
    ctx: &LogDrainContext<'_, R>,
    offsets: &mut LogDrainOffsets,
    rpc_timeout: Duration,
    cancel: &CancelToken,
    max_chunks: usize,
) {
    drain_remote_log_stream(
        ctx,
        ctx.log_path,
        &mut offsets.stdout,
        LogStream::Stdout,
        rpc_timeout,
        cancel,
        max_chunks,
    )
    .await;
    drain_remote_log_stream(
        ctx,
        ctx.err_path,
        &mut offsets.stderr,
        LogStream::Stderr,
        rpc_timeout,
        cancel,
        max_chunks,
    )
    .await;
}

async fn abort_slurm_job<R: SlurmCommandRunner>(
    executor: &SlurmExecutor<R>,
    ctx: &LogDrainContext<'_, R>,
    job_id: &str,
    offsets: &mut LogDrainOffsets,
    termination: ExecTermination,
    start: Instant,
) -> ExecOutcome {
    let cleanup_cancel = CancelToken::new();
    if let Ok(scancel_cmd) = build_scancel_command(job_id) {
        let _ = executor
            .runner
            .run_remote(
                ctx.profile,
                &scancel_cmd,
                executor.cancel_timeout,
                &cleanup_cancel,
            )
            .await;
    }
    let drain_timeout = executor.cancel_timeout.min(FINAL_DRAIN_CAP_TIMEOUT);
    drain_both_remote_logs(
        ctx,
        offsets,
        drain_timeout,
        &cleanup_cancel,
        MAX_DRAIN_CHUNKS_ON_ABORT,
    )
    .await;
    ExecOutcome {
        exit_code: None,
        os_pid: None,
        termination,
        duration_ms: elapsed_ms(start),
    }
}

async fn execute_slurm<R: SlurmCommandRunner>(
    executor: &SlurmExecutor<R>,
    request: &ExecRequest,
    cancel: CancelToken,
    sink: Arc<dyn LogStreamSink>,
) -> Result<ExecOutcome, CoreError> {
    let (profile_name, spec_gpus, spec_time_mins) = match &request.target {
        ExecTargetSpec::Slurm {
            profile,
            gpus,
            time_limit_mins,
        } => (profile.as_str(), *gpus, *time_limit_mins),
        _ => {
            return Err(CoreError::InvalidInput(
                "SlurmExecutor only accepts slurm execution targets".to_owned(),
            ));
        }
    };

    request.target.validate()?;
    validate_timeout_secs(request.timeout_secs)?;
    validate_env_map(&request.env)?;
    let exp_id = validate_slurm_exp_id(request.exp_id.as_str())?;

    let profile = executor
        .profiles
        .get(profile_name)
        .ok_or_else(|| CoreError::NotFound(format!("slurm profile not found: {profile_name}")))?;
    profile.validate(profile_name)?;

    let script_rel = format!("{SLURM_ARTIFACTS_REL_DIR}/{exp_id}.sh");
    let log_rel = format!("{SLURM_ARTIFACTS_REL_DIR}/{exp_id}.log");
    let err_rel = format!("{SLURM_ARTIFACTS_REL_DIR}/{exp_id}.err");
    let jobid_rel = format!("{SLURM_ARTIFACTS_REL_DIR}/{exp_id}.jobid");

    let slurm_dir = join_remote_path(&profile.ssh.remote_workdir, SLURM_ARTIFACTS_REL_DIR)?;
    let script_path = join_remote_path(&profile.ssh.remote_workdir, &script_rel)?;
    let log_path = join_remote_path(&profile.ssh.remote_workdir, &log_rel)?;
    let err_path = join_remote_path(&profile.ssh.remote_workdir, &err_rel)?;
    let jobid_path = join_remote_path(&profile.ssh.remote_workdir, &jobid_rel)?;

    let script_body = build_sbatch_script(
        &profile.ssh.remote_workdir,
        &request.cwd_rel,
        &request.env,
        &request.command,
    )?;
    let write_script_cmd =
        build_atomic_write_script_command(&slurm_dir, &script_path, &script_body)?;
    let sbatch_cmd = build_sbatch_command(
        profile,
        spec_gpus,
        spec_time_mins,
        exp_id,
        &script_rel,
        &log_rel,
        &err_rel,
    )?;

    if cancel.is_cancelled() {
        return Ok(ExecOutcome {
            exit_code: None,
            os_pid: None,
            termination: ExecTermination::Cancelled,
            duration_ms: 0,
        });
    }

    let start = Instant::now();
    let total_deadline = bounded_tokio_deadline(
        tokio::time::Instant::now(),
        Duration::from_secs(request.timeout_secs),
        MAX_BOUNDED_DURATION,
    );

    let write_timeout = executor
        .rpc_timeout
        .min(total_deadline.saturating_duration_since(tokio::time::Instant::now()));
    if write_timeout.is_zero() {
        return Ok(ExecOutcome {
            exit_code: None,
            os_pid: None,
            termination: ExecTermination::TimedOut,
            duration_ms: elapsed_ms(start),
        });
    }
    let write_out = match executor
        .runner
        .run_remote(profile, &write_script_cmd, write_timeout, &cancel)
        .await
    {
        Ok(out) => out,
        Err(err) => {
            if cancel.is_cancelled() {
                return Ok(ExecOutcome {
                    exit_code: None,
                    os_pid: None,
                    termination: ExecTermination::Cancelled,
                    duration_ms: elapsed_ms(start),
                });
            }
            if matches!(err, CoreError::ExecutionTimeout { .. })
                || tokio::time::Instant::now() >= total_deadline
            {
                return Ok(ExecOutcome {
                    exit_code: None,
                    os_pid: None,
                    termination: ExecTermination::TimedOut,
                    duration_ms: elapsed_ms(start),
                });
            }
            return Err(err);
        }
    };
    if write_out.exit_code != 0 {
        return Err(CoreError::ExecutionFailure(format!(
            "failed to write remote slurm script (exit {}): {}",
            write_out.exit_code,
            sanitize_snippet(&write_out.stderr)
        )));
    }

    if cancel.is_cancelled() {
        return Ok(ExecOutcome {
            exit_code: None,
            os_pid: None,
            termination: ExecTermination::Cancelled,
            duration_ms: elapsed_ms(start),
        });
    }
    let submit_remaining = total_deadline.saturating_duration_since(tokio::time::Instant::now());
    if submit_remaining.is_zero() {
        return Ok(ExecOutcome {
            exit_code: None,
            os_pid: None,
            termination: ExecTermination::TimedOut,
            duration_ms: elapsed_ms(start),
        });
    }

    let submit_out = match executor
        .runner
        .run_remote(
            profile,
            &sbatch_cmd,
            executor.rpc_timeout.min(submit_remaining),
            &cancel,
        )
        .await
    {
        Ok(out) => out,
        Err(err) => {
            if cancel.is_cancelled() {
                return Ok(ExecOutcome {
                    exit_code: None,
                    os_pid: None,
                    termination: ExecTermination::Cancelled,
                    duration_ms: elapsed_ms(start),
                });
            }
            if matches!(err, CoreError::ExecutionTimeout { .. })
                || tokio::time::Instant::now() >= total_deadline
            {
                return Ok(ExecOutcome {
                    exit_code: None,
                    os_pid: None,
                    termination: ExecTermination::TimedOut,
                    duration_ms: elapsed_ms(start),
                });
            }
            return Err(err);
        }
    };
    if submit_out.exit_code != 0 {
        return Err(CoreError::ExecutionFailure(format!(
            "sbatch submission failed (exit {}): {}",
            submit_out.exit_code,
            sanitize_snippet(&submit_out.stderr)
        )));
    }

    let job_id = parse_sbatch_job_id(&submit_out.stdout)?;
    let mut offsets = LogDrainOffsets {
        stdout: 0,
        stderr: 0,
    };
    let drain_ctx = LogDrainContext {
        runner: &executor.runner,
        profile,
        log_path: &log_path,
        err_path: &err_path,
        chunk_bytes: executor.log_chunk_bytes,
        sink: &sink,
    };

    if cancel.is_cancelled() {
        return Ok(abort_slurm_job(
            executor,
            &drain_ctx,
            &job_id,
            &mut offsets,
            ExecTermination::Cancelled,
            start,
        )
        .await);
    }

    let write_jobid_cmd = build_write_jobid_command(&jobid_path, &job_id)?;
    let jobid_remaining = total_deadline.saturating_duration_since(tokio::time::Instant::now());
    if !jobid_remaining.is_zero() {
        let _ = executor
            .runner
            .run_remote(
                profile,
                &write_jobid_cmd,
                executor.rpc_timeout.min(jobid_remaining),
                &cancel,
            )
            .await;
    }

    let squeue_cmd = build_squeue_command(&job_id)?;
    let sacct_cmd = build_sacct_command(&job_id)?;

    let mut cancel_watch = CancelWatch::new(cancel.clone());
    let mut poll_interval = executor.poll_initial;
    let mut last_terminal_state: Option<SlurmJobState> = None;
    let mut consecutive_squeue_errors: u32 = 0;

    loop {
        if cancel.is_cancelled() {
            return Ok(abort_slurm_job(
                executor,
                &drain_ctx,
                &job_id,
                &mut offsets,
                ExecTermination::Cancelled,
                start,
            )
            .await);
        }

        let now = tokio::time::Instant::now();
        if now >= total_deadline {
            return Ok(abort_slurm_job(
                executor,
                &drain_ctx,
                &job_id,
                &mut offsets,
                ExecTermination::TimedOut,
                start,
            )
            .await);
        }

        let remaining = total_deadline.saturating_duration_since(now);
        let step_timeout = executor.rpc_timeout.min(remaining);

        let squeue_res = executor
            .runner
            .run_remote(profile, &squeue_cmd, step_timeout, &cancel)
            .await;

        let squeue_state = match squeue_res {
            Ok(out) => {
                if out.exit_code == 0 {
                    consecutive_squeue_errors = 0;
                    parse_squeue_state(&out.stdout)
                } else if out.stdout.trim().is_empty() {
                    let probe_rem = total_deadline
                        .saturating_duration_since(tokio::time::Instant::now())
                        .min(executor.rpc_timeout);
                    if !probe_rem.is_zero()
                        && let Ok(sacct_probe) = executor
                            .runner
                            .run_remote(profile, &sacct_cmd, probe_rem, &cancel)
                            .await
                        && parse_sacct_result(&sacct_probe.stdout, &job_id).is_some()
                    {
                        None
                    } else {
                        consecutive_squeue_errors = consecutive_squeue_errors.saturating_add(1);
                        if consecutive_squeue_errors >= MAX_CONSECUTIVE_SQUEUE_ERRORS {
                            return Err(CoreError::ExecutionFailure(format!(
                                "squeue polling failed for job {job_id} (exit {}): {}",
                                out.exit_code,
                                sanitize_snippet(&out.stderr)
                            )));
                        }
                        Some(SlurmJobState::Running)
                    }
                } else {
                    consecutive_squeue_errors = 0;
                    parse_squeue_state(&out.stdout)
                }
            }
            Err(err) => {
                if cancel.is_cancelled() {
                    return Ok(abort_slurm_job(
                        executor,
                        &drain_ctx,
                        &job_id,
                        &mut offsets,
                        ExecTermination::Cancelled,
                        start,
                    )
                    .await);
                }
                if matches!(err, CoreError::ExecutionTimeout { .. })
                    || tokio::time::Instant::now() >= total_deadline
                {
                    return Ok(abort_slurm_job(
                        executor,
                        &drain_ctx,
                        &job_id,
                        &mut offsets,
                        ExecTermination::TimedOut,
                        start,
                    )
                    .await);
                }
                consecutive_squeue_errors = consecutive_squeue_errors.saturating_add(1);
                if consecutive_squeue_errors >= MAX_CONSECUTIVE_SQUEUE_ERRORS {
                    return Err(err);
                }
                Some(SlurmJobState::Running)
            }
        };

        let drain_remaining = total_deadline
            .saturating_duration_since(tokio::time::Instant::now())
            .min(executor.rpc_timeout);
        if !drain_remaining.is_zero() {
            drain_both_remote_logs(
                &drain_ctx,
                &mut offsets,
                drain_remaining,
                &cancel,
                MAX_DRAIN_CHUNKS_PER_POLL,
            )
            .await;
        }

        if cancel.is_cancelled() {
            return Ok(abort_slurm_job(
                executor,
                &drain_ctx,
                &job_id,
                &mut offsets,
                ExecTermination::Cancelled,
                start,
            )
            .await);
        }

        match squeue_state {
            None => {
                break;
            }
            Some(state) if state.is_terminal() => {
                last_terminal_state = Some(state);
                break;
            }
            Some(_) => {}
        }

        match sleep_poll_interval(poll_interval, &mut cancel_watch, total_deadline).await {
            PollSleepOutcome::Elapsed => {
                poll_interval = poll_interval.saturating_mul(2).min(executor.poll_max);
            }
            PollSleepOutcome::Cancelled => {
                return Ok(abort_slurm_job(
                    executor,
                    &drain_ctx,
                    &job_id,
                    &mut offsets,
                    ExecTermination::Cancelled,
                    start,
                )
                .await);
            }
            PollSleepOutcome::TimedOut => {
                return Ok(abort_slurm_job(
                    executor,
                    &drain_ctx,
                    &job_id,
                    &mut offsets,
                    ExecTermination::TimedOut,
                    start,
                )
                .await);
            }
        }
    }

    let final_cancel = CancelToken::new();
    let final_timeout = executor.rpc_timeout.min(FINAL_DRAIN_CAP_TIMEOUT);
    drain_both_remote_logs(
        &drain_ctx,
        &mut offsets,
        final_timeout,
        &final_cancel,
        MAX_DRAIN_CHUNKS_PER_POLL,
    )
    .await;

    let mut sacct_result = match executor
        .runner
        .run_remote(profile, &sacct_cmd, executor.rpc_timeout, &final_cancel)
        .await
    {
        Ok(out) if out.exit_code == 0 => parse_sacct_result(&out.stdout, &job_id),
        _ => None,
    };

    if sacct_result.is_none() && last_terminal_state.is_none() {
        let retry_delay = executor.poll_initial.min(SACCT_RETRY_CAP_DELAY);
        tokio::time::sleep(retry_delay).await;
        if let Ok(out) = executor
            .runner
            .run_remote(profile, &sacct_cmd, executor.rpc_timeout, &final_cancel)
            .await
            && out.exit_code == 0
        {
            sacct_result = parse_sacct_result(&out.stdout, &job_id);
        }
    }

    let (termination, exit_code) = if let Some(sacct) = sacct_result {
        map_slurm_state_to_outcome(&sacct.state, sacct.exit_code)
    } else if let Some(state) = last_terminal_state {
        map_slurm_state_to_outcome(state.as_slurm_str(), None)
    } else {
        (ExecTermination::Completed, Some(0))
    };

    Ok(ExecOutcome {
        exit_code,
        os_pid: None,
        termination,
        duration_ms: elapsed_ms(start),
    })
}

impl<R: SlurmCommandRunner> CommandExecutor for SlurmExecutor<R> {
    fn target_kind(&self) -> ExecTargetKind {
        ExecTargetKind::Slurm
    }

    fn execute<'a>(
        &'a self,
        request: &'a ExecRequest,
        cancel: CancelToken,
        sink: Arc<dyn LogStreamSink>,
    ) -> Pin<Box<dyn Future<Output = Result<ExecOutcome, CoreError>> + Send + 'a>> {
        Box::pin(execute_slurm(self, request, cancel, sink))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::path::PathBuf;

    use siftrun_core::{ErrorCode, ExecTermination, SlurmProfileConfig, SshProfileConfig};

    use super::{
        MAX_SLURM_RPC_BYTES, SlurmJobState, SlurmSacctResult, build_sbatch_command,
        build_sbatch_script, build_tail_chunk_command, map_slurm_state_to_outcome,
        parse_sacct_result, parse_sbatch_job_id, parse_squeue_state,
    };

    fn sample_slurm_profile() -> SlurmProfileConfig {
        SlurmProfileConfig {
            ssh: SshProfileConfig {
                host: "login.cluster.edu".to_owned(),
                port: 22,
                user: "researcher".to_owned(),
                key_path: PathBuf::from("/keys/id_ed25519"),
                known_hosts_path: PathBuf::from("/keys/known_hosts"),
                remote_workdir: "/scratch/lab".to_owned(),
            },
            partition: Some("gpu".to_owned()),
            qos: Some("normal".to_owned()),
            account: Some("lab_ai".to_owned()),
            default_time_limit_mins: Some(120),
            extra_sbatch_args: vec!["--mem=64G".to_owned(), "--cpus-per-task=4".to_owned()],
        }
    }

    #[test]
    fn build_sbatch_script_quotes_adversarial_env_and_argv_safely() -> Result<(), Box<dyn Error>> {
        let mut env = BTreeMap::new();
        env.insert(
            "PROMPT".to_owned(),
            "hello 'world' $(id) `uname` ; rm -rf /\nline2".to_owned(),
        );
        env.insert("CUDA_VISIBLE_DEVICES".to_owned(), "0".to_owned());

        let argv = vec![
            "python3".to_owned(),
            "train.py".to_owned(),
            "--note=it's $(bad)".to_owned(),
        ];

        let script = build_sbatch_script("/scratch/lab", "runs/exp_01", &env, &argv)?;
        assert!(script.starts_with("#!/usr/bin/env bash\nset -euo pipefail\n"));
        assert!(script.contains("cd -- '/scratch/lab/runs/exp_01'"));
        assert!(script.contains("CUDA_VISIBLE_DEVICES='0'"));
        assert!(script.contains("PROMPT='hello '\\''world'\\'' $(id) `uname` ; rm -rf /\nline2'"));
        assert!(script.contains("&& exec -- 'python3' 'train.py' '--note=it'\\''s $(bad)'\n"));
        Ok(())
    }

    #[test]
    fn build_sbatch_command_emits_expected_quoted_flags() -> Result<(), Box<dyn Error>> {
        let profile = sample_slurm_profile();
        let cmd = build_sbatch_command(
            &profile,
            Some(2),
            Some(90),
            "exp_01",
            ".siftrun/slurm/exp_01.sh",
            ".siftrun/slurm/exp_01.log",
            ".siftrun/slurm/exp_01.err",
        )?;
        assert!(cmd.starts_with("sbatch --parsable "));
        assert!(cmd.contains("--job-name='siftrun-exp_01'"));
        assert!(cmd.contains("--output='/scratch/lab/.siftrun/slurm/exp_01.log'"));
        assert!(cmd.contains("--error='/scratch/lab/.siftrun/slurm/exp_01.err'"));
        assert!(cmd.contains("--partition 'gpu'"));
        assert!(cmd.contains("--qos 'normal'"));
        assert!(cmd.contains("--account 'lab_ai'"));
        assert!(cmd.contains("'--gres=gpu:2'"));
        assert!(cmd.contains("'--time=90'"));
        assert!(cmd.contains("'--mem=64G'"));
        assert!(cmd.contains("'--cpus-per-task=4'"));
        assert!(cmd.ends_with("'/scratch/lab/.siftrun/slurm/exp_01.sh'"));
        Ok(())
    }

    #[test]
    fn parse_sbatch_job_id_handles_cluster_suffix_and_rejects_invalid() -> Result<(), Box<dyn Error>>
    {
        assert_eq!(parse_sbatch_job_id("12345\n")?, "12345");
        assert_eq!(parse_sbatch_job_id("  987654;cluster_a \r\n")?, "987654");

        for invalid in [
            "", "   ", "0", "000", "abc", "123abc", "-5", "123\n456", ";cluster",
        ] {
            let err = parse_sbatch_job_id(invalid)
                .err()
                .ok_or_else(|| format!("expected failure for sbatch stdout {invalid:?}"))?;
            assert_eq!(err.code(), ErrorCode::ExecutionFailure, "input={invalid:?}");
        }
        Ok(())
    }

    #[test]
    fn build_tail_chunk_command_uses_saturating_one_based_offset() -> Result<(), Box<dyn Error>> {
        let cmd = build_tail_chunk_command("/scratch/lab/.siftrun/slurm/exp_01.log", 0, 1024)?;
        assert_eq!(
            cmd,
            "tail -c +1 '/scratch/lab/.siftrun/slurm/exp_01.log' 2>/dev/null | head -c 1024"
        );

        let max_cmd =
            build_tail_chunk_command("/scratch/lab/out.log", u64::MAX, MAX_SLURM_RPC_BYTES)?;
        assert!(max_cmd.starts_with(&format!("tail -c +{} ", u64::MAX)));

        assert!(build_tail_chunk_command("/scratch/lab/out.log", 0, 0).is_err());
        assert!(
            build_tail_chunk_command("/scratch/lab/out.log", 0, MAX_SLURM_RPC_BYTES + 1).is_err()
        );
        assert!(build_tail_chunk_command("-bad", 0, 1024).is_err());
        Ok(())
    }

    #[test]
    fn parse_squeue_and_sacct_and_outcome_mapping_cover_all_states() {
        assert_eq!(parse_squeue_state(""), None);
        assert_eq!(parse_squeue_state("   \n"), None);
        assert_eq!(
            parse_squeue_state("PENDING\n"),
            Some(SlurmJobState::Pending)
        );
        assert_eq!(parse_squeue_state("PD\n"), Some(SlurmJobState::Pending));
        assert_eq!(
            parse_squeue_state("RUNNING\n"),
            Some(SlurmJobState::Running)
        );
        assert_eq!(
            parse_squeue_state("COMPLETING\n"),
            Some(SlurmJobState::Completing)
        );
        assert_eq!(
            parse_squeue_state("COMPLETED\n"),
            Some(SlurmJobState::Completed)
        );
        assert_eq!(
            parse_squeue_state("CANCELLED+\n"),
            Some(SlurmJobState::Cancelled)
        );
        assert_eq!(
            parse_squeue_state("OUT_OF_MEMORY\n"),
            Some(SlurmJobState::OutOfMemory)
        );

        let sacct_raw = "12345.batch|FAILED|1:0\n12345.extern|COMPLETED|0:0\n12345|COMPLETED|0:0\n";
        assert_eq!(
            parse_sacct_result(sacct_raw, "12345"),
            Some(SlurmSacctResult {
                job_id: "12345".to_owned(),
                state: "COMPLETED".to_owned(),
                exit_code: Some(0),
                signal: None,
            })
        );

        let sacct_oom = "12345|OUT_OF_MEMORY|0:9\n12345.batch|OUT_OF_MEMORY|0:9\n";
        assert_eq!(
            parse_sacct_result(sacct_oom, "12345"),
            Some(SlurmSacctResult {
                job_id: "12345".to_owned(),
                state: "OUT_OF_MEMORY".to_owned(),
                exit_code: Some(137),
                signal: Some(9),
            })
        );

        let sacct_only_substeps = "12345.batch|COMPLETED|0:0\n12345.extern|COMPLETED|0:0\n";
        assert_eq!(parse_sacct_result(sacct_only_substeps, "12345"), None);

        assert_eq!(
            map_slurm_state_to_outcome("COMPLETED", Some(0)),
            (ExecTermination::Completed, Some(0))
        );
        assert_eq!(
            map_slurm_state_to_outcome("COMPLETED", None),
            (ExecTermination::Completed, Some(0))
        );
        assert_eq!(
            map_slurm_state_to_outcome("FAILED", Some(2)),
            (ExecTermination::Completed, Some(2))
        );
        assert_eq!(
            map_slurm_state_to_outcome("FAILED", Some(0)),
            (ExecTermination::Completed, Some(1))
        );
        assert_eq!(
            map_slurm_state_to_outcome("NODE_FAIL", None),
            (ExecTermination::Completed, Some(1))
        );
        assert_eq!(
            map_slurm_state_to_outcome("PREEMPTED", None),
            (ExecTermination::Completed, Some(1))
        );
        assert_eq!(
            map_slurm_state_to_outcome("OUT_OF_MEMORY", None),
            (ExecTermination::Completed, Some(137))
        );
        assert_eq!(
            map_slurm_state_to_outcome("BOOT_FAIL", None),
            (ExecTermination::Completed, Some(1))
        );
        assert_eq!(
            map_slurm_state_to_outcome("DEADLINE", None),
            (ExecTermination::Completed, Some(1))
        );
        assert_eq!(
            map_slurm_state_to_outcome("TIMEOUT", Some(0)),
            (ExecTermination::TimedOut, None)
        );
        assert_eq!(
            map_slurm_state_to_outcome("CANCELLED by 1000", Some(0)),
            (ExecTermination::Cancelled, None)
        );
    }
}
