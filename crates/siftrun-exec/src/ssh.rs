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
    ExecTargetSpec, ExecTermination, LogStream, LogStreamSink, SshProfileConfig,
    validate_timeout_secs,
};

use crate::local::{CancelWatch, DEFAULT_STREAM_ENV};
use crate::posix::build_remote_exec_command;

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const DISCONNECT_GRACE_TIMEOUT: Duration = Duration::from_secs(1);
const SSH_EXTENDED_DATA_STDERR: u32 = 1;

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
}

impl SshExecutor {
    pub fn new(profiles: BTreeMap<String, SshProfileConfig>) -> Self {
        Self {
            profiles,
            verifier: Arc::new(KnownHostsFileVerifier),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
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
        }
    }

    pub fn with_connect_timeout(mut self, connect_timeout: Duration) -> Self {
        self.connect_timeout = connect_timeout;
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

async fn execute_ssh(
    executor: &SshExecutor,
    request: &ExecRequest,
    cancel: CancelToken,
    sink: Arc<dyn LogStreamSink>,
) -> Result<ExecOutcome, CoreError> {
    let profile_name = match &request.target {
        ExecTargetSpec::Ssh { profile } => profile.as_str(),
        ExecTargetSpec::Local => {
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

    let key_path = expand_tilde_path(&profile.key_path);
    let known_hosts_path = expand_tilde_path(&profile.known_hosts_path);
    let secret_key = russh::keys::load_secret_key(&key_path, None).map_err(|err| {
        CoreError::ExecutionFailure(format!(
            "failed to load ssh private key '{}' for profile '{profile_name}': {err}",
            key_path.display()
        ))
    })?;

    if cancel.is_cancelled() {
        return Ok(ExecOutcome {
            exit_code: None,
            os_pid: None,
            termination: ExecTermination::Cancelled,
            duration_ms: 0,
        });
    }

    let start = Instant::now();
    let total_deadline = tokio::time::Instant::now() + Duration::from_secs(request.timeout_secs);
    let connect_deadline = std::cmp::min(
        total_deadline,
        tokio::time::Instant::now() + executor.connect_timeout,
    );

    let rejection_reason = Arc::new(Mutex::new(None));
    let handler = SshClientHandler {
        host: profile.host.clone(),
        port: profile.port,
        known_hosts_path,
        verifier: Arc::clone(&executor.verifier),
        rejection_reason: Arc::clone(&rejection_reason),
    };

    let mut config = russh::client::Config::default();
    config.inactivity_timeout = Some(Duration::from_secs(request.timeout_secs.saturating_add(5)));
    let config = Arc::new(config);

    let mut cancel_watch = CancelWatch::new(cancel);
    let connect_res = race_until(
        russh::client::connect(config, (profile.host.as_str(), profile.port), handler),
        &mut cancel_watch,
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
        RaceOutcome::Cancelled => {
            return Ok(ExecOutcome {
                exit_code: None,
                os_pid: None,
                termination: ExecTermination::Cancelled,
                duration_ms: elapsed_ms(start),
            });
        }
        RaceOutcome::TimedOut => {
            return Ok(ExecOutcome {
                exit_code: None,
                os_pid: None,
                termination: ExecTermination::TimedOut,
                duration_ms: elapsed_ms(start),
            });
        }
    };

    let rsa_hash = if secret_key.algorithm().is_rsa() {
        match race_until(
            session.best_supported_rsa_hash(),
            &mut cancel_watch,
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
                return Ok(ExecOutcome {
                    exit_code: None,
                    os_pid: None,
                    termination: ExecTermination::Cancelled,
                    duration_ms: elapsed_ms(start),
                });
            }
            RaceOutcome::TimedOut => {
                let _ = tokio::time::timeout(
                    DISCONNECT_GRACE_TIMEOUT,
                    session.disconnect(Disconnect::ByApplication, "timeout", "en"),
                )
                .await;
                return Ok(ExecOutcome {
                    exit_code: None,
                    os_pid: None,
                    termination: ExecTermination::TimedOut,
                    duration_ms: elapsed_ms(start),
                });
            }
        }
    } else {
        None
    };

    let key_with_alg = PrivateKeyWithHashAlg::new(Arc::new(secret_key), rsa_hash);
    match race_until(
        session.authenticate_publickey(&profile.user, key_with_alg),
        &mut cancel_watch,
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
            return Ok(ExecOutcome {
                exit_code: None,
                os_pid: None,
                termination: ExecTermination::Cancelled,
                duration_ms: elapsed_ms(start),
            });
        }
        RaceOutcome::TimedOut => {
            let _ = tokio::time::timeout(
                DISCONNECT_GRACE_TIMEOUT,
                session.disconnect(Disconnect::ByApplication, "timeout", "en"),
            )
            .await;
            return Ok(ExecOutcome {
                exit_code: None,
                os_pid: None,
                termination: ExecTermination::TimedOut,
                duration_ms: elapsed_ms(start),
            });
        }
    }

    let mut channel = match race_until(
        session.channel_open_session(),
        &mut cancel_watch,
        total_deadline,
    )
    .await
    {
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
            return Ok(ExecOutcome {
                exit_code: None,
                os_pid: None,
                termination: ExecTermination::Cancelled,
                duration_ms: elapsed_ms(start),
            });
        }
        RaceOutcome::TimedOut => {
            let _ = tokio::time::timeout(
                DISCONNECT_GRACE_TIMEOUT,
                session.disconnect(Disconnect::ByApplication, "timeout", "en"),
            )
            .await;
            return Ok(ExecOutcome {
                exit_code: None,
                os_pid: None,
                termination: ExecTermination::TimedOut,
                duration_ms: elapsed_ms(start),
            });
        }
    };

    match race_until(
        channel.exec(true, remote_command.into_bytes()),
        &mut cancel_watch,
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
            return Ok(ExecOutcome {
                exit_code: None,
                os_pid: None,
                termination: ExecTermination::Cancelled,
                duration_ms: elapsed_ms(start),
            });
        }
        RaceOutcome::TimedOut => {
            let _ = tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.close()).await;
            let _ = tokio::time::timeout(
                DISCONNECT_GRACE_TIMEOUT,
                session.disconnect(Disconnect::ByApplication, "timeout", "en"),
            )
            .await;
            return Ok(ExecOutcome {
                exit_code: None,
                os_pid: None,
                termination: ExecTermination::TimedOut,
                duration_ms: elapsed_ms(start),
            });
        }
    }

    let mut exit_code: Option<i32> = None;
    let mut termination = ExecTermination::Completed;
    let mut deadline_sleep = pin!(tokio::time::sleep_until(total_deadline));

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
                sink.on_chunk(LogStream::Stdout, data.as_ref());
            }
            RaceOutcome::Ready(Some(ChannelMsg::ExtendedData { data, ext })) => {
                if ext == SSH_EXTENDED_DATA_STDERR {
                    sink.on_chunk(LogStream::Stderr, data.as_ref());
                }
            }
            RaceOutcome::Ready(Some(ChannelMsg::ExitStatus { exit_status })) => {
                exit_code = Some(i32::try_from(exit_status).unwrap_or(i32::MAX));
            }
            RaceOutcome::Ready(Some(ChannelMsg::Close)) | RaceOutcome::Ready(None) => {
                break;
            }
            RaceOutcome::Ready(Some(_)) => {}
            RaceOutcome::Cancelled => {
                termination = ExecTermination::Cancelled;
                exit_code = None;
                let _ =
                    tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.signal(Sig::TERM)).await;
                let _ = tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.close()).await;
                let _ = tokio::time::timeout(
                    DISCONNECT_GRACE_TIMEOUT,
                    session.disconnect(Disconnect::ByApplication, "cancelled", "en"),
                )
                .await;
                break;
            }
            RaceOutcome::TimedOut => {
                termination = ExecTermination::TimedOut;
                exit_code = None;
                let _ =
                    tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.signal(Sig::TERM)).await;
                let _ = tokio::time::timeout(DISCONNECT_GRACE_TIMEOUT, channel.close()).await;
                let _ = tokio::time::timeout(
                    DISCONNECT_GRACE_TIMEOUT,
                    session.disconnect(Disconnect::ByApplication, "timeout", "en"),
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
