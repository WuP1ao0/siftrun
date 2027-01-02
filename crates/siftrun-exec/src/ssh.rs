use std::borrow::Cow;
use std::collections::BTreeMap;
use std::future::{Future, poll_fn};
use std::path::{Path, PathBuf};
use std::pin::{Pin, pin};
use std::sync::{Arc, Mutex};
use std::task::Poll;
use std::time::{Duration, Instant};

use russh::keys::{PrivateKeyWithHashAlg, PublicKeyOrCertificate, check_known_hosts_path};
use russh::{ChannelMsg, Disconnect, Sig};
use siftrun_core::{
    CancelToken, CommandExecutor, CoreError, ExecOutcome, ExecRequest, ExecTargetKind,
    ExecTargetSpec, ExecTermination, LogStream, LogStreamSink, MAX_TIMEOUT_SECS,
    SlurmProfileConfig, SshProfileConfig, validate_timeout_secs,
};

use crate::local::{CancelWatch, DEFAULT_STREAM_ENV};
use crate::posix::build_remote_exec_command;
use crate::slurm::{
    DEFAULT_SLURM_RPC_TIMEOUT, MAX_SLURM_RPC_BYTES, RemoteCmdOutput, SlurmCommandRunner,
};

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const DISCONNECT_GRACE_TIMEOUT: Duration = Duration::from_secs(1);
const REMOTE_TERM_GRACE_TIMEOUT: Duration = Duration::from_millis(250);
const MAX_BOUNDED_DURATION: Duration = Duration::from_secs(MAX_TIMEOUT_SECS);
const SSH_EXTENDED_DATA_STDERR: u32 = 1;
const MAX_EXIT_SIGNAL_NAME_BYTES: usize = 32;
const MAX_EXIT_SIGNAL_ERROR_BYTES: usize = 160;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostKeyDecision {
    Accept,
    Reject { reason: String },
}

pub trait HostKeyVerifier: Send + Sync {
    fn verify_host_key(
        &self,
        host: &str,
        port: u16,
        known_hosts_path: &Path,
        server_key: &PublicKeyOrCertificate,
    ) -> Result<HostKeyDecision, CoreError>;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct KnownHostsFileVerifier;

impl HostKeyVerifier for KnownHostsFileVerifier {
    fn verify_host_key(
        &self,
        host: &str,
        port: u16,
        known_hosts_path: &Path,
        server_key: &PublicKeyOrCertificate,
    ) -> Result<HostKeyDecision, CoreError> {
        let resolved = expand_tilde_path(known_hosts_path);
        if !resolved.is_file() {
            return Ok(HostKeyDecision::Reject {
                reason: format!(
                    "known_hosts file does not exist or is not a file: {}",
                    resolved.display()
                ),
            });
        }
        let pubkey = match server_key {
            PublicKeyOrCertificate::PublicKey { key, .. } => key,
            PublicKeyOrCertificate::Certificate(_) => {
                return Ok(HostKeyDecision::Reject {
                    reason: format!(
                        "host certificate authentication is not permitted for {host}:{port}"
                    ),
                });
            }
        };

        let normalized_pubkey = russh::keys::PublicKey::from(pubkey.key_data().clone());
        match check_known_hosts_path(host, port, &normalized_pubkey, &resolved) {
            Ok(true) => Ok(HostKeyDecision::Accept),
            Ok(false) => Ok(HostKeyDecision::Reject {
                reason: format!("untrusted unknown host key for {host}:{port}"),
            }),
            Err(err) => Ok(HostKeyDecision::Reject {
                reason: format!("host key mismatch or parse failure for {host}:{port}: {err}"),
            }),
        }
    }
}

pub struct SshExecutor {
    profiles: BTreeMap<String, SshProfileConfig>,
    verifier: Arc<dyn HostKeyVerifier>,
    connect_timeout: Duration,
    term_grace_timeout: Duration,
}

impl SshExecutor {
    pub fn new(profiles: BTreeMap<String, SshProfileConfig>) -> Self {
        Self {
            profiles,
            verifier: Arc::new(KnownHostsFileVerifier),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            term_grace_timeout: REMOTE_TERM_GRACE_TIMEOUT,
        }
    }

    pub fn with_verifier(
        profiles: BTreeMap<String, SshProfileConfig>,
        verifier: Arc<dyn HostKeyVerifier>,
    ) -> Self {
        Self {
            profiles,
            verifier,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            term_grace_timeout: REMOTE_TERM_GRACE_TIMEOUT,
        }
    }

    pub fn with_connect_timeout(mut self, connect_timeout: Duration) -> Self {
        self.connect_timeout = connect_timeout.min(MAX_BOUNDED_DURATION);
        self
    }

    pub fn with_term_grace_timeout(mut self, grace: Duration) -> Self {
        self.term_grace_timeout = grace.min(MAX_BOUNDED_DURATION);
        self
    }

    pub fn profile(&self, name: &str) -> Option<&SshProfileConfig> {
        self.profiles.get(name)
    }
}

struct SshClientHandler {
    host: String,
    port: u16,
    known_hosts_path: PathBuf,
    verifier: Arc<dyn HostKeyVerifier>,
    rejection_reason: Arc<Mutex<Option<String>>>,
}

impl russh::client::Handler for SshClientHandler {
    type Error = russh::Error;

    async fn check_server_key(
        &mut self,
        server_public_key: &PublicKeyOrCertificate,
    ) -> Result<bool, Self::Error> {
        match self.verifier.verify_host_key(
            &self.host,
            self.port,
            &self.known_hosts_path,
            server_public_key,
        ) {
            Ok(HostKeyDecision::Accept) => Ok(true),
            Ok(HostKeyDecision::Reject { reason }) => {
                record_rejection(&self.rejection_reason, reason);
                Ok(false)
            }
            Err(err) => {
                record_rejection(&self.rejection_reason, err.to_string());
                Ok(false)
            }
        }
    }
}

fn record_rejection(slot: &Arc<Mutex<Option<String>>>, reason: String) {
    let mut guard = match slot.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *guard = Some(reason);
}

fn take_rejection(slot: &Arc<Mutex<Option<String>>>) -> Option<String> {
    let mut guard = match slot.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.take()
}

fn expand_tilde_path(path: &Path) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };
    let remainder = if raw == "~" {
        ""
    } else if let Some(rest) = raw.strip_prefix("~/") {
        rest
    } else if let Some(rest) = raw.strip_prefix("~\\") {
        rest
    } else {
        return path.to_path_buf();
    };
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"));
    let Some(home_dir) = home else {
        return path.to_path_buf();
    };
    let mut expanded = PathBuf::from(home_dir);
    if !remainder.is_empty() {
        expanded.push(remainder);
    }
    expanded
}

pub fn validate_ssh_profile(name: &str, profile: &SshProfileConfig) -> Result<(), CoreError> {
    if name.trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "ssh profile name must not be empty".to_owned(),
        ));
    }
    let host = profile.host.trim();
    if host.is_empty() || host.chars().any(char::is_whitespace) || host.contains('\0') {
        return Err(CoreError::InvalidInput(format!(
            "ssh profile '{name}' has invalid host"
        )));
    }
    if profile.port == 0 {
        return Err(CoreError::InvalidInput(format!(
            "ssh profile '{name}' port must be non-zero"
        )));
    }
    let user = profile.user.trim();
    if user.is_empty() || user.chars().any(char::is_whitespace) || user.contains('\0') {
        return Err(CoreError::InvalidInput(format!(
            "ssh profile '{name}' has invalid user"
        )));
    }
    if profile.remote_workdir.trim().is_empty() || profile.remote_workdir.contains('\0') {
        return Err(CoreError::InvalidInput(format!(
            "ssh profile '{name}' has invalid remote_workdir"
        )));
    }
    if profile.key_path.as_os_str().is_empty() {
        return Err(CoreError::InvalidInput(format!(
            "ssh profile '{name}' key_path must not be empty"
        )));
    }
    if profile.known_hosts_path.as_os_str().is_empty() {
        return Err(CoreError::InvalidInput(format!(
            "ssh profile '{name}' known_hosts_path must not be empty"
        )));
    }
    Ok(())
}

enum RaceOutcome<T> {
    Ready(T),
    Cancelled,
    TimedOut,
}

async fn race_until<F, T>(
    fut: F,
    cancel_watch: &mut CancelWatch,
    deadline: tokio::time::Instant,
) -> RaceOutcome<T>
where
    F: Future<Output = T>,
{
    let mut main_fut = pin!(fut);
    let mut sleep_fut = pin!(tokio::time::sleep_until(deadline));

    poll_fn(|cx| {
        if let Poll::Ready(value) = main_fut.as_mut().poll(cx) {
            return Poll::Ready(RaceOutcome::Ready(value));
        }
        if cancel_watch.poll_cancelled(cx).is_ready() {
            return Poll::Ready(RaceOutcome::Cancelled);
        }
        if sleep_fut.as_mut().poll(cx).is_ready() {
            return Poll::Ready(RaceOutcome::TimedOut);
        }
        Poll::Pending
    })
    .await
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn effective_remote_env(request_env: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut effective = request_env.clone();
    for (key, value) in DEFAULT_STREAM_ENV {
        effective
            .entry(key.to_owned())
            .or_insert_with(|| value.to_owned());
    }
    effective
}

fn sanitize_ssh_diagnostic_text(raw: &str, max_bytes: usize) -> String {
    let mut out = String::new();
    let mut pending_space = false;
    for ch in raw.chars() {
        if ch.is_whitespace() {
            if !out.is_empty() {
                pending_space = true;
            }
            continue;
        }
        if ch.is_control() {
            continue;
        }
        let needed = ch.len_utf8().saturating_add(usize::from(pending_space));
        if out.len().saturating_add(needed) > max_bytes {
            break;
        }
        if pending_space {
            out.push(' ');
            pending_space = false;
        }
        out.push(ch);
    }
    out
}

fn strip_ascii_sig_prefix(input: &str) -> &str {
    if input.len() >= 3 && input.as_bytes()[..3].eq_ignore_ascii_case(b"SIG") {
        &input[3..]
    } else {
        input
    }
}

fn map_named_signal_token(token: &str) -> Option<(i32, &'static str, i32)> {
    if token.eq_ignore_ascii_case("HUP") {
        Some((1, "SIGHUP", 129))
    } else if token.eq_ignore_ascii_case("INT") {
        Some((2, "SIGINT", 130))
    } else if token.eq_ignore_ascii_case("QUIT") {
        Some((3, "SIGQUIT", 131))
    } else if token.eq_ignore_ascii_case("ILL") {
        Some((4, "SIGILL", 132))
    } else if token.eq_ignore_ascii_case("ABRT") {
        Some((6, "SIGABRT", 134))
    } else if token.eq_ignore_ascii_case("BUS") {
        Some((7, "SIGBUS", 135))
    } else if token.eq_ignore_ascii_case("FPE") {
        Some((8, "SIGFPE", 136))
    } else if token.eq_ignore_ascii_case("KILL") {
        Some((9, "SIGKILL", 137))
    } else if token.eq_ignore_ascii_case("USR1") {
        Some((10, "SIGUSR1", 138))
    } else if token.eq_ignore_ascii_case("SEGV") {
        Some((11, "SIGSEGV", 139))
    } else if token.eq_ignore_ascii_case("USR2") {
        Some((12, "SIGUSR2", 140))
    } else if token.eq_ignore_ascii_case("PIPE") {
        Some((13, "SIGPIPE", 141))
    } else if token.eq_ignore_ascii_case("ALRM") {
        Some((14, "SIGALRM", 142))
    } else if token.eq_ignore_ascii_case("TERM") {
        Some((15, "SIGTERM", 143))
    } else if token.eq_ignore_ascii_case("XCPU") {
        Some((24, "SIGXCPU", 152))
    } else if token.eq_ignore_ascii_case("SYS") {
        Some((31, "SIGSYS", 159))
    } else {
        None
    }
}

pub fn map_ssh_exit_signal(sig: &Sig) -> (Option<i32>, Cow<'static, str>, Option<i32>) {
    match sig {
        Sig::HUP => (Some(1), Cow::Borrowed("SIGHUP"), Some(129)),
        Sig::INT => (Some(2), Cow::Borrowed("SIGINT"), Some(130)),
        Sig::QUIT => (Some(3), Cow::Borrowed("SIGQUIT"), Some(131)),
        Sig::ILL => (Some(4), Cow::Borrowed("SIGILL"), Some(132)),
        Sig::ABRT => (Some(6), Cow::Borrowed("SIGABRT"), Some(134)),
        Sig::FPE => (Some(8), Cow::Borrowed("SIGFPE"), Some(136)),
        Sig::KILL => (Some(9), Cow::Borrowed("SIGKILL"), Some(137)),
        Sig::USR1 => (Some(10), Cow::Borrowed("SIGUSR1"), Some(138)),
        Sig::SEGV => (Some(11), Cow::Borrowed("SIGSEGV"), Some(139)),
        Sig::PIPE => (Some(13), Cow::Borrowed("SIGPIPE"), Some(141)),
        Sig::ALRM => (Some(14), Cow::Borrowed("SIGALRM"), Some(142)),
        Sig::TERM => (Some(15), Cow::Borrowed("SIGTERM"), Some(143)),
        Sig::Custom(raw) => {
            let trimmed = raw.trim();
            let token = strip_ascii_sig_prefix(trimmed);
            if let Some((num, name, exit_code)) = map_named_signal_token(token) {
                return (Some(num), Cow::Borrowed(name), Some(exit_code));
            }
            let sanitized = sanitize_ssh_diagnostic_text(raw, MAX_EXIT_SIGNAL_NAME_BYTES);
            if sanitized.is_empty() {
                (None, Cow::Borrowed("UNKNOWN"), None)
            } else {
                (None, Cow::Owned(sanitized), None)
            }
        }
    }
}

pub fn format_ssh_exit_signal_line(sig: &Sig, core_dumped: bool, error_message: &str) -> String {
    let (sig_num, sig_name, exit_code) = map_ssh_exit_signal(sig);
    let mut line = match (sig_num, exit_code) {
        (Some(num), Some(code)) => {
            let detail = crate::describe_crash_exit_code(code).unwrap_or(sig_name.as_ref());
            format!("[siftrun] terminated_by_signal: signal {num}, exit_code {code} ({detail})")
        }
        _ => format!("[siftrun] terminated_by_signal: signal {sig_name}"),
    };
    if core_dumped {
        line.push_str("; core_dumped");
    }
    if !error_message.trim().is_empty() {
        let sanitized_error =
            sanitize_ssh_diagnostic_text(error_message, MAX_EXIT_SIGNAL_ERROR_BYTES);
        if !sanitized_error.is_empty() {
            line.push_str("; ");
            line.push_str(&sanitized_error);
        }
    }
    line.push('\n');
    line
}

enum ChannelOutputConsumer<'a> {
    Sink(&'a Arc<dyn LogStreamSink>),
    BoundedCapture {
        stdout: &'a mut Vec<u8>,
        stderr: &'a mut Vec<u8>,
        max_bytes: usize,
        stdout_truncated: &'a mut bool,
        stderr_truncated: &'a mut bool,
    },
}

impl ChannelOutputConsumer<'_> {
    fn push(&mut self, stream: LogStream, bytes: &[u8]) {
        match self {
            Self::Sink(sink) => sink.on_chunk(stream, bytes),
            Self::BoundedCapture {
                stdout,
                stderr,
                max_bytes,
                stdout_truncated,
                stderr_truncated,
            } => {
                let (buf, truncated) = match stream {
                    LogStream::Stdout => (stdout, stdout_truncated),
                    LogStream::Stderr => (stderr, stderr_truncated),
                };
                let remaining = max_bytes.saturating_sub(buf.len());
                if remaining > 0 {
                    let take = remaining.min(bytes.len());
                    buf.extend_from_slice(&bytes[..take]);
                }
                if bytes.len() > remaining {
                    **truncated = true;
                }
            }
        }
    }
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

async fn terminate_remote_channel(
    channel: &mut russh::Channel<russh::client::Msg>,
    session: &mut russh::client::Handle<SshClientHandler>,
    consumer: &mut ChannelOutputConsumer<'_>,
    grace: Duration,
    disconnect_reason: &'static str,
) {
    let _ = tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.signal(Sig::TERM)).await;

    let grace_deadline = bounded_tokio_deadline(
        tokio::time::Instant::now(),
        grace,
        REMOTE_TERM_GRACE_TIMEOUT,
    );
    let mut remote_exited = false;
    loop {
        let now = tokio::time::Instant::now();
        if now >= grace_deadline {
            break;
        }
        let remaining = grace_deadline.saturating_duration_since(now);
        match tokio::time::timeout(remaining, channel.wait()).await {
            Ok(Some(ChannelMsg::Data { data })) => {
                consumer.push(LogStream::Stdout, data.as_ref());
            }
            Ok(Some(ChannelMsg::ExtendedData { data, ext })) => {
                if ext == SSH_EXTENDED_DATA_STDERR {
                    consumer.push(LogStream::Stderr, data.as_ref());
                }
            }
            Ok(Some(
                ChannelMsg::Close | ChannelMsg::ExitStatus { .. } | ChannelMsg::ExitSignal { .. },
            ))
            | Ok(None) => {
                remote_exited = true;
                break;
            }
            Ok(Some(_)) => {}
            Err(_) => {
                break;
            }
        }
    }

    if !remote_exited {
        let _ = tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.signal(Sig::KILL)).await;
    }

    let _ = tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.close()).await;
    let _ = tokio::time::timeout(
        DISCONNECT_GRACE_TIMEOUT,
        session.disconnect(Disconnect::ByApplication, disconnect_reason, "en"),
    )
    .await;
}

enum OpenChannelOutcome {
    Opened {
        session: russh::client::Handle<SshClientHandler>,
        channel: russh::Channel<russh::client::Msg>,
    },
    Cancelled,
    TimedOut,
}

struct SshExecOpenParams<'a> {
    profile_name: &'a str,
    profile: &'a SshProfileConfig,
    verifier: &'a Arc<dyn HostKeyVerifier>,
    connect_timeout: Duration,
    inactivity_timeout: Duration,
    remote_command: String,
    total_deadline: tokio::time::Instant,
}

async fn open_authenticated_exec_channel(
    params: SshExecOpenParams<'_>,
    cancel_watch: &mut CancelWatch,
) -> Result<OpenChannelOutcome, CoreError> {
    let profile_name = params.profile_name;
    let profile = params.profile;
    let total_deadline = params.total_deadline;

    let key_path = expand_tilde_path(&profile.key_path);
    let known_hosts_path = expand_tilde_path(&profile.known_hosts_path);
    let secret_key = russh::keys::load_secret_key(&key_path, None).map_err(|err| {
        CoreError::ExecutionFailure(format!(
            "failed to load ssh private key '{}' for profile '{profile_name}': {err}",
            key_path.display()
        ))
    })?;

    let connect_deadline = std::cmp::min(
        total_deadline,
        bounded_tokio_deadline(
            tokio::time::Instant::now(),
            params.connect_timeout,
            DEFAULT_CONNECT_TIMEOUT,
        ),
    );

    let rejection_reason = Arc::new(Mutex::new(None));
    let handler = SshClientHandler {
        host: profile.host.clone(),
        port: profile.port,
        known_hosts_path,
        verifier: Arc::clone(params.verifier),
        rejection_reason: Arc::clone(&rejection_reason),
    };

    let mut config = russh::client::Config::default();
    config.inactivity_timeout = Some(params.inactivity_timeout);
    let config = Arc::new(config);

    let connect_res = race_until(
        russh::client::connect(config, (profile.host.as_str(), profile.port), handler),
        cancel_watch,
        connect_deadline,
    )
    .await;

    let mut session = match connect_res {
        RaceOutcome::Ready(Ok(handle)) => handle,
        RaceOutcome::Ready(Err(err)) => {
            let detail = take_rejection(&rejection_reason)
                .map(|reason| format!("{reason} ({err})"))
                .unwrap_or_else(|| err.to_string());
            return Err(CoreError::ExecutionFailure(format!(
                "ssh connect failed for profile '{profile_name}': {detail}"
            )));
        }
        RaceOutcome::Cancelled => return Ok(OpenChannelOutcome::Cancelled),
        RaceOutcome::TimedOut => return Ok(OpenChannelOutcome::TimedOut),
    };

    let rsa_hash = if secret_key.algorithm().is_rsa() {
        match race_until(
            session.best_supported_rsa_hash(),
            cancel_watch,
            total_deadline,
        )
        .await
        {
            RaceOutcome::Ready(Ok(opt)) => opt.flatten(),
            RaceOutcome::Ready(Err(err)) => {
                let _ = tokio::time::timeout(
                    DISCONNECT_GRACE_TIMEOUT,
                    session.disconnect(Disconnect::ByApplication, "rsa negotiation failed", "en"),
                )
                .await;
                return Err(CoreError::ExecutionFailure(format!(
                    "ssh rsa hash negotiation failed: {err}"
                )));
            }
            RaceOutcome::Cancelled => {
                let _ = tokio::time::timeout(
                    DISCONNECT_GRACE_TIMEOUT,
                    session.disconnect(Disconnect::ByApplication, "cancelled", "en"),
                )
                .await;
                return Ok(OpenChannelOutcome::Cancelled);
            }
            RaceOutcome::TimedOut => {
                let _ = tokio::time::timeout(
                    DISCONNECT_GRACE_TIMEOUT,
                    session.disconnect(Disconnect::ByApplication, "timeout", "en"),
                )
                .await;
                return Ok(OpenChannelOutcome::TimedOut);
            }
        }
    } else {
        None
    };

    let key_with_alg = PrivateKeyWithHashAlg::new(Arc::new(secret_key), rsa_hash);
    match race_until(
        session.authenticate_publickey(&profile.user, key_with_alg),
        cancel_watch,
        total_deadline,
    )
    .await
    {
        RaceOutcome::Ready(Ok(auth_result)) if auth_result.success() => {}
        RaceOutcome::Ready(Ok(_)) => {
            let _ = tokio::time::timeout(
                DISCONNECT_GRACE_TIMEOUT,
                session.disconnect(Disconnect::ByApplication, "auth rejected", "en"),
            )
            .await;
            return Err(CoreError::ExecutionFailure(format!(
                "ssh publickey authentication rejected for profile '{profile_name}'"
            )));
        }
        RaceOutcome::Ready(Err(err)) => {
            let _ = tokio::time::timeout(
                DISCONNECT_GRACE_TIMEOUT,
                session.disconnect(Disconnect::ByApplication, "auth error", "en"),
            )
            .await;
            return Err(CoreError::ExecutionFailure(format!(
                "ssh authentication error for profile '{profile_name}': {err}"
            )));
        }
        RaceOutcome::Cancelled => {
            let _ = tokio::time::timeout(
                DISCONNECT_GRACE_TIMEOUT,
                session.disconnect(Disconnect::ByApplication, "cancelled", "en"),
            )
            .await;
            return Ok(OpenChannelOutcome::Cancelled);
        }
        RaceOutcome::TimedOut => {
            let _ = tokio::time::timeout(
                DISCONNECT_GRACE_TIMEOUT,
                session.disconnect(Disconnect::ByApplication, "timeout", "en"),
            )
            .await;
            return Ok(OpenChannelOutcome::TimedOut);
        }
    }

    let channel =
        match race_until(session.channel_open_session(), cancel_watch, total_deadline).await {
            RaceOutcome::Ready(Ok(ch)) => ch,
            RaceOutcome::Ready(Err(err)) => {
                let _ = tokio::time::timeout(
                    DISCONNECT_GRACE_TIMEOUT,
                    session.disconnect(Disconnect::ByApplication, "channel open failed", "en"),
                )
                .await;
                return Err(CoreError::ExecutionFailure(format!(
                    "ssh channel open failed: {err}"
                )));
            }
            RaceOutcome::Cancelled => {
                let _ = tokio::time::timeout(
                    DISCONNECT_GRACE_TIMEOUT,
                    session.disconnect(Disconnect::ByApplication, "cancelled", "en"),
                )
                .await;
                return Ok(OpenChannelOutcome::Cancelled);
            }
            RaceOutcome::TimedOut => {
                let _ = tokio::time::timeout(
                    DISCONNECT_GRACE_TIMEOUT,
                    session.disconnect(Disconnect::ByApplication, "timeout", "en"),
                )
                .await;
                return Ok(OpenChannelOutcome::TimedOut);
            }
        };

    match race_until(
        channel.exec(true, params.remote_command.into_bytes()),
        cancel_watch,
        total_deadline,
    )
    .await
    {
        RaceOutcome::Ready(Ok(())) => {}
        RaceOutcome::Ready(Err(err)) => {
            let _ = tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.close()).await;
            let _ = tokio::time::timeout(
                DISCONNECT_GRACE_TIMEOUT,
                session.disconnect(Disconnect::ByApplication, "exec failed", "en"),
            )
            .await;
            return Err(CoreError::ExecutionFailure(format!(
                "ssh exec request failed: {err}"
            )));
        }
        RaceOutcome::Cancelled => {
            let _ = tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.close()).await;
            let _ = tokio::time::timeout(
                DISCONNECT_GRACE_TIMEOUT,
                session.disconnect(Disconnect::ByApplication, "cancelled", "en"),
            )
            .await;
            return Ok(OpenChannelOutcome::Cancelled);
        }
        RaceOutcome::TimedOut => {
            let _ = tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.close()).await;
            let _ = tokio::time::timeout(
                DISCONNECT_GRACE_TIMEOUT,
                session.disconnect(Disconnect::ByApplication, "timeout", "en"),
            )
            .await;
            return Ok(OpenChannelOutcome::TimedOut);
        }
    }

    let _ = tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.eof()).await;
    Ok(OpenChannelOutcome::Opened { session, channel })
}

pub struct SshRemoteCommandRunner {
    verifier: Arc<dyn HostKeyVerifier>,
    connect_timeout: Duration,
    term_grace_timeout: Duration,
    max_output_bytes: usize,
}

impl Default for SshRemoteCommandRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl SshRemoteCommandRunner {
    pub fn new() -> Self {
        Self {
            verifier: Arc::new(KnownHostsFileVerifier),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            term_grace_timeout: REMOTE_TERM_GRACE_TIMEOUT,
            max_output_bytes: MAX_SLURM_RPC_BYTES,
        }
    }

    pub fn with_verifier(verifier: Arc<dyn HostKeyVerifier>) -> Self {
        Self {
            verifier,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            term_grace_timeout: REMOTE_TERM_GRACE_TIMEOUT,
            max_output_bytes: MAX_SLURM_RPC_BYTES,
        }
    }

    pub fn with_connect_timeout(mut self, connect_timeout: Duration) -> Self {
        self.connect_timeout = connect_timeout.min(MAX_BOUNDED_DURATION);
        self
    }

    pub fn with_term_grace_timeout(mut self, grace: Duration) -> Self {
        self.term_grace_timeout = grace.min(MAX_BOUNDED_DURATION);
        self
    }

    pub fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = max_output_bytes.clamp(1, MAX_SLURM_RPC_BYTES);
        self
    }

    async fn run_remote_inner(
        &self,
        profile: &SlurmProfileConfig,
        command: &str,
        timeout: Duration,
        cancel: &CancelToken,
    ) -> Result<RemoteCmdOutput, CoreError> {
        validate_ssh_profile("slurm", &profile.ssh)?;
        if command.trim().is_empty() || command.contains('\0') {
            return Err(CoreError::InvalidInput(
                "remote ssh command must not be empty or contain NUL bytes".to_owned(),
            ));
        }
        if cancel.is_cancelled() {
            return Err(CoreError::ExecutionFailure(
                "ssh remote command cancelled".to_owned(),
            ));
        }
        if timeout.is_zero() {
            return Err(CoreError::ExecutionTimeout { timeout_secs: 0 });
        }

        let bounded_timeout = timeout.min(MAX_BOUNDED_DURATION);
        let total_deadline = bounded_tokio_deadline(
            tokio::time::Instant::now(),
            bounded_timeout,
            DEFAULT_SLURM_RPC_TIMEOUT,
        );
        let inactivity_timeout = bounded_timeout.saturating_add(Duration::from_secs(5));
        let mut cancel_watch = CancelWatch::new(cancel.clone());

        let (mut session, mut channel) = match open_authenticated_exec_channel(
            SshExecOpenParams {
                profile_name: "slurm",
                profile: &profile.ssh,
                verifier: &self.verifier,
                connect_timeout: self.connect_timeout,
                inactivity_timeout,
                remote_command: command.to_owned(),
                total_deadline,
            },
            &mut cancel_watch,
        )
        .await?
        {
            OpenChannelOutcome::Opened { session, channel } => (session, channel),
            OpenChannelOutcome::Cancelled => {
                return Err(CoreError::ExecutionFailure(
                    "ssh remote command cancelled".to_owned(),
                ));
            }
            OpenChannelOutcome::TimedOut => {
                return Err(CoreError::ExecutionTimeout {
                    timeout_secs: timeout.as_secs().max(1),
                });
            }
        };

        let mut stdout_buf = Vec::new();
        let mut stderr_buf = Vec::new();
        let mut stdout_truncated = false;
        let mut stderr_truncated = false;
        let mut exit_code: Option<i32> = None;
        let mut deadline_sleep = pin!(tokio::time::sleep_until(total_deadline));

        let mut consumer = ChannelOutputConsumer::BoundedCapture {
            stdout: &mut stdout_buf,
            stderr: &mut stderr_buf,
            max_bytes: self.max_output_bytes,
            stdout_truncated: &mut stdout_truncated,
            stderr_truncated: &mut stderr_truncated,
        };

        loop {
            let step = {
                let mut wait_msg = pin!(channel.wait());
                poll_fn(|cx| {
                    if let Poll::Ready(msg) = wait_msg.as_mut().poll(cx) {
                        return Poll::Ready(RaceOutcome::Ready(msg));
                    }
                    if cancel_watch.poll_cancelled(cx).is_ready() {
                        return Poll::Ready(RaceOutcome::Cancelled);
                    }
                    if deadline_sleep.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(RaceOutcome::TimedOut);
                    }
                    Poll::Pending
                })
                .await
            };

            match step {
                RaceOutcome::Ready(Some(ChannelMsg::Data { data })) => {
                    consumer.push(LogStream::Stdout, data.as_ref());
                }
                RaceOutcome::Ready(Some(ChannelMsg::ExtendedData { data, ext })) => {
                    if ext == SSH_EXTENDED_DATA_STDERR {
                        consumer.push(LogStream::Stderr, data.as_ref());
                    }
                }
                RaceOutcome::Ready(Some(ChannelMsg::ExitStatus { exit_status })) => {
                    exit_code = Some(i32::try_from(exit_status).unwrap_or(i32::MAX));
                }
                RaceOutcome::Ready(Some(ChannelMsg::ExitSignal { signal_name, .. })) => {
                    if exit_code.is_none() {
                        let (_, _, mapped) = map_ssh_exit_signal(&signal_name);
                        exit_code = Some(mapped.unwrap_or(1));
                    }
                }
                RaceOutcome::Ready(Some(ChannelMsg::Close)) | RaceOutcome::Ready(None) => {
                    break;
                }
                RaceOutcome::Ready(Some(_)) => {}
                RaceOutcome::Cancelled => {
                    terminate_remote_channel(
                        &mut channel,
                        &mut session,
                        &mut consumer,
                        self.term_grace_timeout,
                        "cancelled",
                    )
                    .await;
                    return Err(CoreError::ExecutionFailure(
                        "ssh remote command cancelled".to_owned(),
                    ));
                }
                RaceOutcome::TimedOut => {
                    terminate_remote_channel(
                        &mut channel,
                        &mut session,
                        &mut consumer,
                        self.term_grace_timeout,
                        "timeout",
                    )
                    .await;
                    return Err(CoreError::ExecutionTimeout {
                        timeout_secs: timeout.as_secs().max(1),
                    });
                }
            }
        }

        let _ = tokio::time::timeout(
            DISCONNECT_GRACE_TIMEOUT,
            session.disconnect(Disconnect::ByApplication, "completed", "en"),
        )
        .await;

        Ok(RemoteCmdOutput::from_raw_bytes(
            exit_code.unwrap_or(-1),
            stdout_buf,
            stderr_buf,
            stdout_truncated,
            stderr_truncated,
        ))
    }
}

impl SlurmCommandRunner for SshRemoteCommandRunner {
    fn run_remote<'a>(
        &'a self,
        profile: &'a SlurmProfileConfig,
        command: &'a str,
        timeout: Duration,
        cancel: &'a CancelToken,
    ) -> Pin<Box<dyn Future<Output = Result<RemoteCmdOutput, CoreError>> + Send + 'a>> {
        Box::pin(self.run_remote_inner(profile, command, timeout, cancel))
    }
}

async fn execute_ssh(
    executor: &SshExecutor,
    request: &ExecRequest,
    cancel: CancelToken,
    sink: Arc<dyn LogStreamSink>,
) -> Result<ExecOutcome, CoreError> {
    let profile_name = match &request.target {
        ExecTargetSpec::Ssh { profile } => profile.as_str(),
        _ => {
            return Err(CoreError::InvalidInput(
                "SshExecutor only accepts ssh execution targets".to_owned(),
            ));
        }
    };

    validate_timeout_secs(request.timeout_secs)?;
    let profile = executor
        .profiles
        .get(profile_name)
        .ok_or_else(|| CoreError::NotFound(format!("ssh profile not found: {profile_name}")))?;
    validate_ssh_profile(profile_name, profile)?;

    let effective_env = effective_remote_env(&request.env);
    let remote_command = build_remote_exec_command(
        &profile.remote_workdir,
        &request.cwd_rel,
        &effective_env,
        &request.command,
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
    let inactivity_timeout = Duration::from_secs(request.timeout_secs.saturating_add(5));
    let mut cancel_watch = CancelWatch::new(cancel);

    let (mut session, mut channel) = match open_authenticated_exec_channel(
        SshExecOpenParams {
            profile_name,
            profile,
            verifier: &executor.verifier,
            connect_timeout: executor.connect_timeout,
            inactivity_timeout,
            remote_command,
            total_deadline,
        },
        &mut cancel_watch,
    )
    .await?
    {
        OpenChannelOutcome::Opened { session, channel } => (session, channel),
        OpenChannelOutcome::Cancelled => {
            return Ok(ExecOutcome {
                exit_code: None,
                os_pid: None,
                termination: ExecTermination::Cancelled,
                duration_ms: elapsed_ms(start),
            });
        }
        OpenChannelOutcome::TimedOut => {
            return Ok(ExecOutcome {
                exit_code: None,
                os_pid: None,
                termination: ExecTermination::TimedOut,
                duration_ms: elapsed_ms(start),
            });
        }
    };

    let mut exit_code: Option<i32> = None;
    let mut termination = ExecTermination::Completed;
    let mut deadline_sleep = pin!(tokio::time::sleep_until(total_deadline));
    let mut consumer = ChannelOutputConsumer::Sink(&sink);

    loop {
        let step = {
            let mut wait_msg = pin!(channel.wait());
            poll_fn(|cx| {
                if let Poll::Ready(msg) = wait_msg.as_mut().poll(cx) {
                    return Poll::Ready(RaceOutcome::Ready(msg));
                }
                if cancel_watch.poll_cancelled(cx).is_ready() {
                    return Poll::Ready(RaceOutcome::Cancelled);
                }
                if deadline_sleep.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(RaceOutcome::TimedOut);
                }
                Poll::Pending
            })
            .await
        };

        match step {
            RaceOutcome::Ready(Some(ChannelMsg::Data { data })) => {
                consumer.push(LogStream::Stdout, data.as_ref());
            }
            RaceOutcome::Ready(Some(ChannelMsg::ExtendedData { data, ext })) => {
                if ext == SSH_EXTENDED_DATA_STDERR {
                    consumer.push(LogStream::Stderr, data.as_ref());
                }
            }
            RaceOutcome::Ready(Some(ChannelMsg::ExitStatus { exit_status })) => {
                exit_code = Some(i32::try_from(exit_status).unwrap_or(i32::MAX));
            }
            RaceOutcome::Ready(Some(ChannelMsg::ExitSignal {
                signal_name,
                core_dumped,
                error_message,
                ..
            })) => {
                let (_, _, mapped_exit_code) = map_ssh_exit_signal(&signal_name);
                if exit_code.is_none() {
                    exit_code = mapped_exit_code;
                }
                let line = format_ssh_exit_signal_line(&signal_name, core_dumped, &error_message);
                consumer.push(LogStream::Stderr, line.as_bytes());
            }
            RaceOutcome::Ready(Some(ChannelMsg::Close)) | RaceOutcome::Ready(None) => {
                break;
            }
            RaceOutcome::Ready(Some(_)) => {}
            RaceOutcome::Cancelled => {
                termination = ExecTermination::Cancelled;
                exit_code = None;
                terminate_remote_channel(
                    &mut channel,
                    &mut session,
                    &mut consumer,
                    executor.term_grace_timeout,
                    "cancelled",
                )
                .await;
                break;
            }
            RaceOutcome::TimedOut => {
                termination = ExecTermination::TimedOut;
                exit_code = None;
                terminate_remote_channel(
                    &mut channel,
                    &mut session,
                    &mut consumer,
                    executor.term_grace_timeout,
                    "timeout",
                )
                .await;
                break;
            }
        }
    }

    if termination == ExecTermination::Completed {
        let _ = tokio::time::timeout(
            DISCONNECT_GRACE_TIMEOUT,
            session.disconnect(Disconnect::ByApplication, "completed", "en"),
        )
        .await;
    }

    Ok(ExecOutcome {
        exit_code,
        os_pid: None,
        termination,
        duration_ms: elapsed_ms(start),
    })
}

impl CommandExecutor for SshExecutor {
    fn target_kind(&self) -> ExecTargetKind {
        ExecTargetKind::Ssh
    }

    fn execute<'a>(
        &'a self,
        request: &'a ExecRequest,
        cancel: CancelToken,
        sink: Arc<dyn LogStreamSink>,
    ) -> Pin<Box<dyn Future<Output = Result<ExecOutcome, CoreError>> + Send + 'a>> {
        Box::pin(execute_ssh(self, request, cancel, sink))
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use russh::Sig;

    use super::{
        MAX_EXIT_SIGNAL_ERROR_BYTES, MAX_EXIT_SIGNAL_NAME_BYTES, format_ssh_exit_signal_line,
        map_ssh_exit_signal,
    };

    #[test]
    fn map_ssh_exit_signal_covers_all_standard_rfc4254_variants() {
        let cases: [(Sig, i32, &str, i32); 12] = [
            (Sig::HUP, 1, "SIGHUP", 129),
            (Sig::INT, 2, "SIGINT", 130),
            (Sig::QUIT, 3, "SIGQUIT", 131),
            (Sig::ILL, 4, "SIGILL", 132),
            (Sig::ABRT, 6, "SIGABRT", 134),
            (Sig::FPE, 8, "SIGFPE", 136),
            (Sig::KILL, 9, "SIGKILL", 137),
            (Sig::USR1, 10, "SIGUSR1", 138),
            (Sig::SEGV, 11, "SIGSEGV", 139),
            (Sig::PIPE, 13, "SIGPIPE", 141),
            (Sig::ALRM, 14, "SIGALRM", 142),
            (Sig::TERM, 15, "SIGTERM", 143),
        ];

        for (sig, num, name, exit_code) in cases {
            assert_eq!(
                map_ssh_exit_signal(&sig),
                (Some(num), Cow::Borrowed(name), Some(exit_code))
            );
        }
    }

    #[test]
    fn map_ssh_exit_signal_maps_common_linux_custom_signals_with_optional_prefix() {
        assert_eq!(
            map_ssh_exit_signal(&Sig::Custom("BUS".to_owned())),
            (Some(7), Cow::Borrowed("SIGBUS"), Some(135))
        );
        assert_eq!(
            map_ssh_exit_signal(&Sig::Custom("sigbus".to_owned())),
            (Some(7), Cow::Borrowed("SIGBUS"), Some(135))
        );
        assert_eq!(
            map_ssh_exit_signal(&Sig::Custom("USR2".to_owned())),
            (Some(12), Cow::Borrowed("SIGUSR2"), Some(140))
        );
        assert_eq!(
            map_ssh_exit_signal(&Sig::Custom("SIGXCPU".to_owned())),
            (Some(24), Cow::Borrowed("SIGXCPU"), Some(152))
        );
        assert_eq!(
            map_ssh_exit_signal(&Sig::Custom("sys".to_owned())),
            (Some(31), Cow::Borrowed("SIGSYS"), Some(159))
        );
        assert_eq!(
            map_ssh_exit_signal(&Sig::Custom("  SIGKILL ".to_owned())),
            (Some(9), Cow::Borrowed("SIGKILL"), Some(137))
        );
    }

    #[test]
    fn map_ssh_exit_signal_sanitizes_and_bounds_unknown_custom_signals() {
        assert_eq!(
            map_ssh_exit_signal(&Sig::Custom("RTMIN+1\x1b\n\t".to_owned())),
            (None, Cow::Owned("RTMIN+1".to_owned()), None)
        );
        assert_eq!(
            map_ssh_exit_signal(&Sig::Custom(" \x00\x07\n ".to_owned())),
            (None, Cow::Borrowed("UNKNOWN"), None)
        );

        let long_utf8 = "信".repeat(30);
        let (num, name, exit_code) = map_ssh_exit_signal(&Sig::Custom(long_utf8));
        assert_eq!(num, None);
        assert_eq!(exit_code, None);
        assert!(!name.is_empty());
        assert!(name.len() <= MAX_EXIT_SIGNAL_NAME_BYTES);
        assert!(name.chars().all(|ch| ch == '信'));
    }

    #[test]
    fn format_ssh_exit_signal_line_formats_hints_core_dump_and_sanitized_error() {
        assert_eq!(
            format_ssh_exit_signal_line(&Sig::KILL, false, ""),
            "[siftrun] terminated_by_signal: signal 9, exit_code 137 (SIGKILL (likely OOM killer))\n"
        );
        assert_eq!(
            format_ssh_exit_signal_line(&Sig::SEGV, true, "cuda illegal address"),
            "[siftrun] terminated_by_signal: signal 11, exit_code 139 (SIGSEGV (segmentation fault)); core_dumped; cuda illegal address\n"
        );
        assert_eq!(
            format_ssh_exit_signal_line(&Sig::Custom("BUS".to_owned()), false, ""),
            "[siftrun] terminated_by_signal: signal 7, exit_code 135 (SIGBUS)\n"
        );
        assert_eq!(
            format_ssh_exit_signal_line(
                &Sig::Custom("SIGXCPU".to_owned()),
                false,
                "  cpu\t\x00limit\r\nexceeded  "
            ),
            "[siftrun] terminated_by_signal: signal 24, exit_code 152 (SIGXCPU); cpu limit exceeded\n"
        );
        assert_eq!(
            format_ssh_exit_signal_line(&Sig::Custom("RTMIN+3".to_owned()), true, "  \x00\n\t "),
            "[siftrun] terminated_by_signal: signal RTMIN+3; core_dumped\n"
        );

        let long_msg = format!("  {}  ", "界".repeat(80));
        let formatted = format_ssh_exit_signal_line(&Sig::ABRT, false, &long_msg);
        assert!(
            formatted
                .starts_with("[siftrun] terminated_by_signal: signal 6, exit_code 134 (SIGABRT); ")
        );
        assert!(formatted.ends_with('\n'));
        let prefix_len =
            "[siftrun] terminated_by_signal: signal 6, exit_code 134 (SIGABRT); ".len();
        let error_slice = &formatted[prefix_len..formatted.len() - 1];
        assert!(!error_slice.is_empty());
        assert!(error_slice.len() <= MAX_EXIT_SIGNAL_ERROR_BYTES);
        assert!(error_slice.chars().all(|ch| ch == '界'));
    }
}
