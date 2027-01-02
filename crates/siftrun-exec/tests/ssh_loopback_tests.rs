#![cfg(feature = "ssh")]

use std::collections::{BTreeMap, HashSet};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use russh::keys::PrivateKey;
use russh::keys::ssh_key::LineEnding;
use russh::keys::ssh_key::private::Ed25519Keypair;
use russh::server::{
    Auth, ChannelOpenHandle, Config as ServerConfig, Handler, Msg, RunningServerHandle, Server,
    Session, VerifiedPublicKey,
};
use russh::{Channel, ChannelId, Sig};
use siftrun_core::{
    CancelToken, CommandExecutor, ErrorCode, ExecRequest, ExecTargetSpec, ExecTermination,
    ExperimentId, LogStream, LogStreamSink, SlurmProfileConfig, SshProfileConfig,
};
use siftrun_exec::{
    KnownHostsFileVerifier, MAX_SLURM_RPC_BYTES, SlurmCommandRunner, SlurmExecutor, SshExecutor,
    SshRemoteCommandRunner,
};
use tokio::net::TcpListener;
use tokio::sync::{Notify, oneshot};

const TEST_SSH_USER: &str = "siftrun_tester";
const SERVER_HOST_KEY_SEED: u8 = 0x11;
const MISMATCHED_HOST_KEY_SEED: u8 = 0x22;
const AUTHORIZED_CLIENT_KEY_SEED: u8 = 0x33;
const UNAUTHORIZED_CLIENT_KEY_SEED: u8 = 0x44;
const HANG_READY_LINE: &str = "hang-stream-ready\n";
const GRACEFUL_TERM_STDERR_LINE: &str = "graceful-term-flushed-stderr\n";
const STDIN_EOF_OBSERVED_LINE: &str = "stdin-eof-observed\n";

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "siftrun_ssh_loopback_{prefix}_{}_{}",
            std::process::id(),
            nanos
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

struct RecordingSink {
    stdout: Mutex<Vec<u8>>,
    stderr: Mutex<Vec<u8>>,
    stdout_notify: Notify,
}

impl Default for RecordingSink {
    fn default() -> Self {
        Self {
            stdout: Mutex::new(Vec::new()),
            stderr: Mutex::new(Vec::new()),
            stdout_notify: Notify::new(),
        }
    }
}

impl RecordingSink {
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
}

struct ServerState {
    expected_user: String,
    authorized_client_key: russh::keys::PublicKey,
    auth_attempts: AtomicUsize,
    exec_attempts: AtomicUsize,
    channel_eof_count: AtomicUsize,
    signal_term_received: AtomicBool,
    signal_kill_received: AtomicBool,
    channel_closed: AtomicBool,
    termination_notify: Notify,
    last_command: Mutex<Option<String>>,
}

impl ServerState {
    fn new(expected_user: &str, authorized_client_key: russh::keys::PublicKey) -> Self {
        Self {
            expected_user: expected_user.to_owned(),
            authorized_client_key,
            auth_attempts: AtomicUsize::new(0),
            exec_attempts: AtomicUsize::new(0),
            channel_eof_count: AtomicUsize::new(0),
            signal_term_received: AtomicBool::new(false),
            signal_kill_received: AtomicBool::new(false),
            channel_closed: AtomicBool::new(false),
            termination_notify: Notify::new(),
            last_command: Mutex::new(None),
        }
    }

    fn auth_attempts(&self) -> usize {
        self.auth_attempts.load(Ordering::SeqCst)
    }

    fn exec_attempts(&self) -> usize {
        self.exec_attempts.load(Ordering::SeqCst)
    }

    fn channel_eof_count(&self) -> usize {
        self.channel_eof_count.load(Ordering::SeqCst)
    }

    fn signal_term_received(&self) -> bool {
        self.signal_term_received.load(Ordering::SeqCst)
    }

    fn signal_kill_received(&self) -> bool {
        self.signal_kill_received.load(Ordering::SeqCst)
    }

    fn signal_or_close_observed(&self) -> bool {
        self.signal_term_received.load(Ordering::SeqCst)
            || self.signal_kill_received.load(Ordering::SeqCst)
            || self.channel_closed.load(Ordering::SeqCst)
    }

    async fn wait_for_signal_or_close(&self, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let mut notified = pin!(self.termination_notify.notified());
            notified.as_mut().enable();
            if self.signal_or_close_observed() {
                return true;
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            if tokio::time::timeout(remaining, notified).await.is_err() {
                return self.signal_or_close_observed();
            }
        }
    }

    async fn wait_for_signal_kill(&self, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let mut notified = pin!(self.termination_notify.notified());
            notified.as_mut().enable();
            if self.signal_kill_received() {
                return true;
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            if tokio::time::timeout(remaining, notified).await.is_err() {
                return self.signal_kill_received();
            }
        }
    }

    fn last_command(&self) -> Option<String> {
        let guard = match self.last_command.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

    fn record_command(&self, command: String) {
        let mut guard = match self.last_command.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(command);
    }
}

struct LoopbackServerFactory {
    state: Arc<ServerState>,
}

struct LoopbackSessionHandler {
    state: Arc<ServerState>,
    graceful_term_channels: HashSet<ChannelId>,
    eof_waiting_channels: HashSet<ChannelId>,
}

impl Server for LoopbackServerFactory {
    type Handler = LoopbackSessionHandler;

    fn new_client(&mut self, _peer_addr: Option<std::net::SocketAddr>) -> Self::Handler {
        LoopbackSessionHandler {
            state: Arc::clone(&self.state),
            graceful_term_channels: HashSet::new(),
            eof_waiting_channels: HashSet::new(),
        }
    }
}

impl Handler for LoopbackSessionHandler {
    type Error = russh::Error;

    async fn auth_publickey(
        &mut self,
        user: &str,
        key: VerifiedPublicKey<'_>,
    ) -> Result<Auth, Self::Error> {
        self.state.auth_attempts.fetch_add(1, Ordering::SeqCst);
        if user == self.state.expected_user
            && key.public_key.key_data() == self.state.authorized_client_key.key_data()
        {
            Ok(Auth::Accept)
        } else {
            Ok(Auth::reject())
        }
    }

    async fn channel_open_session(
        &mut self,
        _channel: Channel<Msg>,
        reply: ChannelOpenHandle,
        _session: &mut Session,
    ) -> Result<(), Self::Error> {
        reply.accept().await;
        Ok(())
    }

    async fn channel_close(
        &mut self,
        _channel: ChannelId,
        _session: &mut Session,
    ) -> Result<(), Self::Error> {
        self.state.channel_closed.store(true, Ordering::SeqCst);
        self.state.termination_notify.notify_waiters();
        Ok(())
    }

    async fn channel_eof(
        &mut self,
        channel: ChannelId,
        session: &mut Session,
    ) -> Result<(), Self::Error> {
        self.state.channel_eof_count.fetch_add(1, Ordering::SeqCst);
        if self.eof_waiting_channels.remove(&channel) {
            session.data(channel, STDIN_EOF_OBSERVED_LINE.as_bytes().to_vec())?;
            session.exit_status_request(channel, 0)?;
            session.eof(channel)?;
            session.close(channel)?;
        }
        Ok(())
    }

    async fn signal(
        &mut self,
        channel: ChannelId,
        signal: Sig,
        session: &mut Session,
    ) -> Result<(), Self::Error> {
        match signal {
            Sig::TERM => {
                self.state
                    .signal_term_received
                    .store(true, Ordering::SeqCst);
                self.state.termination_notify.notify_waiters();
                if self.graceful_term_channels.remove(&channel) {
                    session.extended_data(
                        channel,
                        1,
                        GRACEFUL_TERM_STDERR_LINE.as_bytes().to_vec(),
                    )?;
                    session.exit_status_request(channel, 143)?;
                    session.eof(channel)?;
                    session.close(channel)?;
                }
            }
            Sig::KILL => {
                self.state
                    .signal_kill_received
                    .store(true, Ordering::SeqCst);
                self.state.termination_notify.notify_waiters();
            }
            _ => {}
        }
        Ok(())
    }

    async fn exec_request(
        &mut self,
        channel: ChannelId,
        data: &[u8],
        session: &mut Session,
    ) -> Result<(), Self::Error> {
        self.state.exec_attempts.fetch_add(1, Ordering::SeqCst);
        let command = String::from_utf8_lossy(data).into_owned();
        self.state.record_command(command.clone());
        session.channel_success(channel)?;

        if command.contains("SIFTRUN_TEST_STREAM_OK") {
            let handle = session.handle();
            tokio::spawn(async move {
                let _ = handle.data(channel, b"stdout-chunk-1\n".to_vec()).await;
                let _ = handle
                    .extended_data(channel, 1, b"stderr-chunk-1\n".to_vec())
                    .await;
                tokio::task::yield_now().await;
                let _ = handle.data(channel, b"stdout-chunk-2\n".to_vec()).await;
                let _ = handle
                    .extended_data(channel, 1, b"stderr-chunk-2\n".to_vec())
                    .await;
                tokio::task::yield_now().await;
                let _ = handle.data(channel, b"stdout-chunk-3\n".to_vec()).await;
                let _ = handle
                    .extended_data(channel, 1, b"stderr-chunk-3\n".to_vec())
                    .await;
                let _ = handle.exit_status_request(channel, 0).await;
                let _ = handle.eof(channel).await;
                let _ = handle.close(channel).await;
            });
        } else if command.contains("SIFTRUN_TEST_EXIT_7") {
            session.extended_data(channel, 1, b"fatal: simulated remote failure\n".to_vec())?;
            session.eof(channel)?;
            session.exit_status_request(channel, 7)?;
            session.close(channel)?;
        } else if command.contains("SIFTRUN_TEST_SIGNAL_KILL") {
            session.exit_signal_request(channel, Sig::KILL, false, "", "")?;
            session.eof(channel)?;
            session.close(channel)?;
        } else if command.contains("SIFTRUN_TEST_SIGNAL_SEGV") {
            session.exit_signal_request(channel, Sig::SEGV, true, "cuda illegal address", "")?;
            session.eof(channel)?;
            session.close(channel)?;
        } else if command.contains("SIFTRUN_TEST_SIGNAL_BUS") {
            session.exit_signal_request(channel, Sig::Custom("BUS".to_owned()), false, "", "")?;
            session.eof(channel)?;
            session.close(channel)?;
        } else if command.contains("SIFTRUN_TEST_GRACEFUL_TERM") {
            self.graceful_term_channels.insert(channel);
            session.data(channel, HANG_READY_LINE.as_bytes().to_vec())?;
        } else if command.contains("SIFTRUN_TEST_HANG") {
            session.data(channel, HANG_READY_LINE.as_bytes().to_vec())?;
        } else if command.contains("SIFTRUN_TEST_WAIT_STDIN_EOF") {
            self.eof_waiting_channels.insert(channel);
        } else if command.ends_with("&& exec -- './run.sh'") {
            session.data(channel, b"relative-exec-ok\n".to_vec())?;
            session.exit_status_request(channel, 0)?;
            session.eof(channel)?;
            session.close(channel)?;
        } else if command.contains("SIFTRUN_TEST_OVERSIZED_RPC") {
            let chunk = vec![b'X'; MAX_SLURM_RPC_BYTES + 4096];
            session.data(channel, chunk)?;
            session.extended_data(channel, 1, b"oversized-err\n".to_vec())?;
            session.exit_status_request(channel, 0)?;
            session.eof(channel)?;
            session.close(channel)?;
        } else if command.contains("SIFTRUN_TEST_SPLIT_UTF8_BYTES") {
            session.data(channel, vec![b'A', b'A', b'A', 0xC3])?;
            session.exit_status_request(channel, 0)?;
            session.eof(channel)?;
            session.close(channel)?;
        } else if command.starts_with("sbatch ") {
            session.data(channel, b"424242\n".to_vec())?;
            session.exit_status_request(channel, 0)?;
            session.eof(channel)?;
            session.close(channel)?;
        } else if command.starts_with("tail -c +1 ") && command.contains(".log'") {
            session.data(channel, b"ssh-slurm-output\n".to_vec())?;
            session.exit_status_request(channel, 0)?;
            session.eof(channel)?;
            session.close(channel)?;
        } else if command.starts_with("mkdir -p -- ")
            || command.contains(".jobid")
            || command.starts_with("squeue ")
            || command.starts_with("tail -c +")
        {
            session.exit_status_request(channel, 0)?;
            session.eof(channel)?;
            session.close(channel)?;
        } else if command.starts_with("sacct ") {
            session.data(channel, b"424242|COMPLETED|0:0\n".to_vec())?;
            session.exit_status_request(channel, 0)?;
            session.eof(channel)?;
            session.close(channel)?;
        } else {
            session.extended_data(channel, 1, b"unexpected test command\n".to_vec())?;
            session.exit_status_request(channel, 127)?;
            session.eof(channel)?;
            session.close(channel)?;
        }

        Ok(())
    }
}

struct LoopbackServer {
    port: u16,
    state: Arc<ServerState>,
    shutdown_handle: Option<RunningServerHandle>,
    server_task: Option<tokio::task::JoinHandle<()>>,
}

impl LoopbackServer {
    async fn start(
        host_key: PrivateKey,
        authorized_client_key: russh::keys::PublicKey,
    ) -> Result<Self, Box<dyn Error>> {
        let mut config = ServerConfig::default();
        config.keys.push(host_key);
        config.auth_rejection_time = Duration::from_millis(50);
        config.auth_rejection_time_initial = Some(Duration::from_millis(10));
        config.inactivity_timeout = Some(Duration::from_secs(30));

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let state = Arc::new(ServerState::new(TEST_SSH_USER, authorized_client_key));
        let factory_state = Arc::clone(&state);

        let (handle_tx, handle_rx) = oneshot::channel();
        let server_task = tokio::spawn(async move {
            let mut factory = LoopbackServerFactory {
                state: factory_state,
            };
            let running = factory.run_on_socket(Arc::new(config), &listener);
            let _ = handle_tx.send(running.handle());
            let _ = running.await;
        });

        let shutdown_handle = handle_rx.await?;
        Ok(Self {
            port,
            state,
            shutdown_handle: Some(shutdown_handle),
            server_task: Some(server_task),
        })
    }

    fn port(&self) -> u16 {
        self.port
    }

    fn state(&self) -> &Arc<ServerState> {
        &self.state
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.shutdown_handle.take() {
            handle.shutdown("test_complete".to_owned());
        }
        if let Some(mut task) = self.server_task.take()
            && tokio::time::timeout(Duration::from_secs(2), &mut task)
                .await
                .is_err()
        {
            task.abort();
            let _ = task.await;
        }
    }
}

impl Drop for LoopbackServer {
    fn drop(&mut self) {
        if let Some(handle) = self.shutdown_handle.take() {
            handle.shutdown("test_drop".to_owned());
        }
        if let Some(task) = self.server_task.take() {
            task.abort();
        }
    }
}

fn build_test_runtime() -> Result<tokio::runtime::Runtime, Box<dyn Error>> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    Ok(rt)
}

fn deterministic_ed25519_key(seed_byte: u8) -> PrivateKey {
    PrivateKey::from(Ed25519Keypair::from_seed(&[seed_byte; 32]))
}

fn write_private_key_file(
    dir: &Path,
    filename: &str,
    key: &PrivateKey,
) -> Result<PathBuf, Box<dyn Error>> {
    let path = dir.join(filename);
    let openssh = key.to_openssh(LineEnding::LF)?;
    std::fs::write(&path, openssh.as_bytes())?;
    Ok(path)
}

fn write_known_hosts_entry(
    dir: &Path,
    filename: &str,
    port: u16,
    host_pubkey: &russh::keys::PublicKey,
) -> Result<PathBuf, Box<dyn Error>> {
    let path = dir.join(filename);
    let pubkey_line = host_pubkey.to_openssh()?;
    let content = format!("[127.0.0.1]:{port} {pubkey_line}\n");
    std::fs::write(&path, content)?;
    Ok(path)
}

fn build_executor(port: u16, key_path: PathBuf, known_hosts_path: PathBuf) -> SshExecutor {
    let mut profiles = BTreeMap::new();
    profiles.insert(
        "loopback".to_owned(),
        SshProfileConfig {
            host: "127.0.0.1".to_owned(),
            port,
            user: TEST_SSH_USER.to_owned(),
            key_path,
            known_hosts_path,
            remote_workdir: "/workspace/remote".to_owned(),
        },
    );
    SshExecutor::new(profiles).with_connect_timeout(Duration::from_secs(5))
}

fn build_exec_request(
    workspace_root: &Path,
    exp_id: &str,
    marker: &str,
    timeout_secs: u64,
) -> Result<ExecRequest, Box<dyn Error>> {
    let mut env = BTreeMap::new();
    env.insert("SIFTRUN_LOOPBACK_ENV".to_owned(), "verified_v2".to_owned());
    Ok(ExecRequest {
        exp_id: ExperimentId::new(exp_id)?,
        workspace_root: workspace_root.to_path_buf(),
        cwd_rel: "runs".to_owned(),
        command: vec!["runner".to_owned(), marker.to_owned()],
        env,
        target: ExecTargetSpec::Ssh {
            profile: "loopback".to_owned(),
        },
        timeout_secs,
    })
}

#[test]
fn ssh_loopback_streams_stdout_stderr_and_returns_exit_zero() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("stream_ok")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);
        let request = build_exec_request(
            temp.path(),
            "exp_ssh_stream_ok",
            "SIFTRUN_TEST_STREAM_OK",
            15,
        )?;
        let sink = Arc::new(RecordingSink::default());
        let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

        let outcome = executor
            .execute(&request, CancelToken::new(), sink_dyn)
            .await?;

        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(0));
        assert_eq!(outcome.os_pid, None);
        assert_eq!(
            sink.stdout_string(),
            "stdout-chunk-1\nstdout-chunk-2\nstdout-chunk-3\n"
        );
        assert_eq!(
            sink.stderr_string(),
            "stderr-chunk-1\nstderr-chunk-2\nstderr-chunk-3\n"
        );
        assert!(!sink.stdout_string().contains("stderr-chunk"));
        assert!(!sink.stderr_string().contains("stdout-chunk"));

        let last_cmd = server
            .state()
            .last_command()
            .ok_or("expected server to record executed command")?;
        assert!(last_cmd.contains("cd -- '/workspace/remote/runs'"));
        assert!(last_cmd.contains("SIFTRUN_LOOPBACK_ENV='verified_v2'"));
        assert!(last_cmd.contains("SIFTRUN_TEST_STREAM_OK"));

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_propagates_nonzero_exit_code() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("exit_7")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);
        let request = build_exec_request(temp.path(), "exp_ssh_exit_7", "SIFTRUN_TEST_EXIT_7", 15)?;
        let sink = Arc::new(RecordingSink::default());
        let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

        let outcome = executor
            .execute(&request, CancelToken::new(), sink_dyn)
            .await?;

        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(7));
        assert!(sink.stdout_string().is_empty());
        assert_eq!(sink.stderr_string(), "fatal: simulated remote failure\n");

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_rejects_mismatched_host_key() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("mismatched_host_key")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let mismatched_key = deterministic_ed25519_key(MISMATCHED_HOST_KEY_SEED);
    let mismatched_pub = mismatched_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &mismatched_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);
        let request = build_exec_request(
            temp.path(),
            "exp_ssh_host_mismatch",
            "SIFTRUN_TEST_STREAM_OK",
            15,
        )?;
        let sink: Arc<dyn LogStreamSink> = Arc::new(RecordingSink::default());

        let err = executor
            .execute(&request, CancelToken::new(), sink)
            .await
            .err()
            .ok_or("expected mismatched host key rejection")?;

        assert_eq!(err.code(), ErrorCode::ExecutionFailure);
        assert!(err.to_string().contains("mismatch"));
        assert_eq!(server.state().auth_attempts(), 0);
        assert_eq!(server.state().exec_attempts(), 0);

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_rejects_unknown_host_entry() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("unknown_host")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;
    let empty_known_hosts_path = temp.path().join("known_hosts_empty");
    std::fs::write(&empty_known_hosts_path, "")?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let wrong_port = if server.port() == u16::MAX {
            server.port() - 1
        } else {
            server.port() + 1
        };
        let other_port_known_hosts_path = write_known_hosts_entry(
            temp.path(),
            "known_hosts_other_port",
            wrong_port,
            &server_pub,
        )?;

        let sink: Arc<dyn LogStreamSink> = Arc::new(RecordingSink::default());
        let request = build_exec_request(
            temp.path(),
            "exp_ssh_unknown_host",
            "SIFTRUN_TEST_STREAM_OK",
            15,
        )?;

        let executor_empty =
            build_executor(server.port(), key_path.clone(), empty_known_hosts_path);
        let err_empty = executor_empty
            .execute(&request, CancelToken::new(), Arc::clone(&sink))
            .await
            .err()
            .ok_or("expected unknown host rejection with empty known_hosts")?;
        assert_eq!(err_empty.code(), ErrorCode::ExecutionFailure);
        assert!(err_empty.to_string().contains("unknown host"));

        let executor_other_port =
            build_executor(server.port(), key_path, other_port_known_hosts_path);
        let err_other_port = executor_other_port
            .execute(&request, CancelToken::new(), sink)
            .await
            .err()
            .ok_or("expected unknown host rejection with wrong port entry")?;
        assert_eq!(err_other_port.code(), ErrorCode::ExecutionFailure);
        assert!(err_other_port.to_string().contains("unknown host"));

        assert_eq!(server.state().auth_attempts(), 0);
        assert_eq!(server.state().exec_attempts(), 0);

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_rejects_unauthorized_client_key() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("unauthorized_client")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let authorized_client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let authorized_client_pub = authorized_client_key.public_key().clone();
    let unauthorized_client_key = deterministic_ed25519_key(UNAUTHORIZED_CLIENT_KEY_SEED);

    let key_path = write_private_key_file(
        temp.path(),
        "unauthorized_id_ed25519",
        &unauthorized_client_key,
    )?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, authorized_client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);
        let request = build_exec_request(
            temp.path(),
            "exp_ssh_unauth_client",
            "SIFTRUN_TEST_STREAM_OK",
            15,
        )?;
        let sink: Arc<dyn LogStreamSink> = Arc::new(RecordingSink::default());

        let err = executor
            .execute(&request, CancelToken::new(), sink)
            .await
            .err()
            .ok_or("expected unauthorized client key rejection")?;

        assert_eq!(err.code(), ErrorCode::ExecutionFailure);
        assert!(err.to_string().contains("authentication rejected"));
        assert!(server.state().auth_attempts() >= 1);
        assert_eq!(server.state().exec_attempts(), 0);

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_cancels_running_command_cleanly() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("cancel")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);
        let request = build_exec_request(temp.path(), "exp_ssh_cancel", "SIFTRUN_TEST_HANG", 30)?;
        let sink = Arc::new(RecordingSink::default());
        let sink_for_wait = Arc::clone(&sink);
        let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

        let cancel = CancelToken::new();
        let trigger = cancel.clone();
        let cancel_task = tokio::spawn(async move {
            let saw_first_line = sink_for_wait
                .wait_for_stdout_substring(HANG_READY_LINE, Duration::from_secs(5))
                .await;
            trigger.cancel();
            saw_first_line
        });

        let start = Instant::now();
        let outcome = executor.execute(&request, cancel, sink_dyn).await?;
        let wall = start.elapsed();
        let saw_first_line = cancel_task.await?;

        assert!(saw_first_line);
        assert_eq!(outcome.termination, ExecTermination::Cancelled);
        assert_eq!(outcome.exit_code, None);
        assert!(wall < Duration::from_secs(2));
        assert!(sink.stdout_string().contains(HANG_READY_LINE));

        assert!(
            server
                .state()
                .wait_for_signal_or_close(Duration::from_secs(1))
                .await
        );

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_enforces_execution_timeout() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("timeout")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);
        let request = build_exec_request(temp.path(), "exp_ssh_timeout", "SIFTRUN_TEST_HANG", 1)?;
        let sink = Arc::new(RecordingSink::default());
        let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

        let start = Instant::now();
        let outcome = executor
            .execute(&request, CancelToken::new(), sink_dyn)
            .await?;
        let wall = start.elapsed();

        assert_eq!(outcome.termination, ExecTermination::TimedOut);
        assert_eq!(outcome.exit_code, None);
        assert!(wall < Duration::from_secs(3));
        assert!(sink.stdout_string().contains(HANG_READY_LINE));
        assert!(
            server
                .state()
                .wait_for_signal_kill(Duration::from_secs(2))
                .await
        );
        assert!(server.state().signal_term_received());
        assert!(server.state().signal_kill_received());

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_defaults_python_streaming_env_and_honors_overrides() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("python_stream_env")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);

        let default_req = ExecRequest {
            exp_id: ExperimentId::new("exp_ssh_env_default")?,
            workspace_root: temp.path().to_path_buf(),
            cwd_rel: "runs".to_owned(),
            command: vec!["runner".to_owned(), "SIFTRUN_TEST_STREAM_OK".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Ssh {
                profile: "loopback".to_owned(),
            },
            timeout_secs: 15,
        };
        let default_sink = Arc::new(RecordingSink::default());
        let default_outcome = executor
            .execute(&default_req, CancelToken::new(), default_sink)
            .await?;
        assert_eq!(default_outcome.termination, ExecTermination::Completed);
        assert_eq!(default_outcome.exit_code, Some(0));
        let default_cmd = server
            .state()
            .last_command()
            .ok_or("expected server to record default env command")?;
        assert!(default_cmd.contains(
            "&& export DEBIAN_FRONTEND='noninteractive' GIT_TERMINAL_PROMPT='0' PIP_NO_INPUT='1' PYTHONIOENCODING='utf-8' PYTHONUNBUFFERED='1' && exec --"
        ));

        let mut override_env = BTreeMap::new();
        override_env.insert("PYTHONUNBUFFERED".to_owned(), "0".to_owned());
        override_env.insert("PYTHONIOENCODING".to_owned(), "ascii".to_owned());
        override_env.insert("CUSTOM_FLAG".to_owned(), "enabled".to_owned());
        let override_req = ExecRequest {
            exp_id: ExperimentId::new("exp_ssh_env_override")?,
            workspace_root: temp.path().to_path_buf(),
            cwd_rel: "runs".to_owned(),
            command: vec!["runner".to_owned(), "SIFTRUN_TEST_STREAM_OK".to_owned()],
            env: override_env,
            target: ExecTargetSpec::Ssh {
                profile: "loopback".to_owned(),
            },
            timeout_secs: 15,
        };
        let override_sink = Arc::new(RecordingSink::default());
        let override_outcome = executor
            .execute(&override_req, CancelToken::new(), override_sink)
            .await?;
        assert_eq!(override_outcome.termination, ExecTermination::Completed);
        assert_eq!(override_outcome.exit_code, Some(0));
        let override_cmd = server
            .state()
            .last_command()
            .ok_or("expected server to record override env command")?;
        assert!(override_cmd.contains(
            "&& export CUSTOM_FLAG='enabled' DEBIAN_FRONTEND='noninteractive' GIT_TERMINAL_PROMPT='0' PIP_NO_INPUT='1' PYTHONIOENCODING='ascii' PYTHONUNBUFFERED='0' && exec --"
        ));
        assert!(!override_cmd.contains("PYTHONUNBUFFERED='1'"));
        assert!(!override_cmd.contains("PYTHONIOENCODING='utf-8'"));

        let mut partial_env = BTreeMap::new();
        partial_env.insert("PYTHONUNBUFFERED".to_owned(), "0".to_owned());
        let partial_req = ExecRequest {
            exp_id: ExperimentId::new("exp_ssh_env_partial")?,
            workspace_root: temp.path().to_path_buf(),
            cwd_rel: "runs".to_owned(),
            command: vec!["runner".to_owned(), "SIFTRUN_TEST_STREAM_OK".to_owned()],
            env: partial_env,
            target: ExecTargetSpec::Ssh {
                profile: "loopback".to_owned(),
            },
            timeout_secs: 15,
        };
        let partial_sink = Arc::new(RecordingSink::default());
        let partial_outcome = executor
            .execute(&partial_req, CancelToken::new(), partial_sink)
            .await?;
        assert_eq!(partial_outcome.termination, ExecTermination::Completed);
        assert_eq!(partial_outcome.exit_code, Some(0));
        let partial_cmd = server
            .state()
            .last_command()
            .ok_or("expected server to record partial override env command")?;
        assert!(partial_cmd.contains(
            "&& export DEBIAN_FRONTEND='noninteractive' GIT_TERMINAL_PROMPT='0' PIP_NO_INPUT='1' PYTHONIOENCODING='utf-8' PYTHONUNBUFFERED='0' && exec --"
        ));

        let mut noninteractive_override_env = BTreeMap::new();
        noninteractive_override_env.insert("GIT_TERMINAL_PROMPT".to_owned(), "1".to_owned());
        noninteractive_override_env.insert("PIP_NO_INPUT".to_owned(), "0".to_owned());
        let noninteractive_override_req = ExecRequest {
            exp_id: ExperimentId::new("exp_ssh_env_noninteractive_override")?,
            workspace_root: temp.path().to_path_buf(),
            cwd_rel: "runs".to_owned(),
            command: vec!["runner".to_owned(), "SIFTRUN_TEST_STREAM_OK".to_owned()],
            env: noninteractive_override_env,
            target: ExecTargetSpec::Ssh {
                profile: "loopback".to_owned(),
            },
            timeout_secs: 15,
        };
        let noninteractive_override_sink = Arc::new(RecordingSink::default());
        let noninteractive_override_outcome = executor
            .execute(
                &noninteractive_override_req,
                CancelToken::new(),
                noninteractive_override_sink,
            )
            .await?;
        assert_eq!(
            noninteractive_override_outcome.termination,
            ExecTermination::Completed
        );
        assert_eq!(noninteractive_override_outcome.exit_code, Some(0));
        let noninteractive_override_cmd = server
            .state()
            .last_command()
            .ok_or("expected server to record noninteractive override env command")?;
        assert!(noninteractive_override_cmd.contains(
            "&& export DEBIAN_FRONTEND='noninteractive' GIT_TERMINAL_PROMPT='1' PIP_NO_INPUT='0' PYTHONIOENCODING='utf-8' PYTHONUNBUFFERED='1' && exec --"
        ));
        assert!(!noninteractive_override_cmd.contains("GIT_TERMINAL_PROMPT='0'"));
        assert!(!noninteractive_override_cmd.contains("PIP_NO_INPUT='1'"));

        let mut debian_override_env = BTreeMap::new();
        debian_override_env.insert("DEBIAN_FRONTEND".to_owned(), "readline".to_owned());
        let debian_override_req = ExecRequest {
            exp_id: ExperimentId::new("exp_ssh_env_debian_override")?,
            workspace_root: temp.path().to_path_buf(),
            cwd_rel: "runs".to_owned(),
            command: vec!["runner".to_owned(), "SIFTRUN_TEST_STREAM_OK".to_owned()],
            env: debian_override_env,
            target: ExecTargetSpec::Ssh {
                profile: "loopback".to_owned(),
            },
            timeout_secs: 15,
        };
        let debian_override_sink = Arc::new(RecordingSink::default());
        let debian_override_outcome = executor
            .execute(
                &debian_override_req,
                CancelToken::new(),
                debian_override_sink,
            )
            .await?;
        assert_eq!(
            debian_override_outcome.termination,
            ExecTermination::Completed
        );
        assert_eq!(debian_override_outcome.exit_code, Some(0));
        let debian_override_cmd = server
            .state()
            .last_command()
            .ok_or("expected server to record debian override env command")?;
        assert!(debian_override_cmd.contains(
            "&& export DEBIAN_FRONTEND='readline' GIT_TERMINAL_PROMPT='0' PIP_NO_INPUT='1' PYTHONIOENCODING='utf-8' PYTHONUNBUFFERED='1' && exec --"
        ));
        assert!(!debian_override_cmd.contains("DEBIAN_FRONTEND='noninteractive'"));

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_maps_exit_signal_kill_to_137_and_oom_diagnostic() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("signal_kill")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);
        let request = build_exec_request(
            temp.path(),
            "exp_ssh_signal_kill",
            "SIFTRUN_TEST_SIGNAL_KILL",
            15,
        )?;
        let sink = Arc::new(RecordingSink::default());
        let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

        let outcome = executor
            .execute(&request, CancelToken::new(), sink_dyn)
            .await?;

        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(137));
        let stderr = sink.stderr_string();
        assert!(stderr.contains("[siftrun] terminated_by_signal"));
        assert!(stderr.contains("SIGKILL (likely OOM killer)"));

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_maps_exit_signal_segv_with_core_dump_and_error_message()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("signal_segv")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);
        let request = build_exec_request(
            temp.path(),
            "exp_ssh_signal_segv",
            "SIFTRUN_TEST_SIGNAL_SEGV",
            15,
        )?;
        let sink = Arc::new(RecordingSink::default());
        let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

        let outcome = executor
            .execute(&request, CancelToken::new(), sink_dyn)
            .await?;

        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(139));
        let stderr = sink.stderr_string();
        assert!(stderr.contains("[siftrun] terminated_by_signal"));
        assert!(stderr.contains("SIGSEGV"));
        assert!(stderr.contains("core_dumped"));
        assert!(stderr.contains("cuda illegal address"));

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_maps_custom_bus_exit_signal_to_135() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("signal_bus")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);
        let request = build_exec_request(
            temp.path(),
            "exp_ssh_signal_bus",
            "SIFTRUN_TEST_SIGNAL_BUS",
            15,
        )?;
        let sink = Arc::new(RecordingSink::default());
        let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

        let outcome = executor
            .execute(&request, CancelToken::new(), sink_dyn)
            .await?;

        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(135));
        let stderr = sink.stderr_string();
        assert!(stderr.contains("[siftrun] terminated_by_signal"));
        assert!(stderr.contains("SIGBUS"));

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_escalates_cancel_from_sigterm_to_sigkill_on_hang() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("cancel_escalate_kill")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path)
            .with_term_grace_timeout(Duration::from_millis(80));
        let request = build_exec_request(
            temp.path(),
            "exp_ssh_escalate_kill",
            "SIFTRUN_TEST_HANG",
            30,
        )?;
        let sink = Arc::new(RecordingSink::default());
        let sink_for_wait = Arc::clone(&sink);
        let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

        let cancel = CancelToken::new();
        let trigger = cancel.clone();
        let cancel_task = tokio::spawn(async move {
            let saw_ready = sink_for_wait
                .wait_for_stdout_substring(HANG_READY_LINE, Duration::from_secs(5))
                .await;
            trigger.cancel();
            saw_ready
        });

        let start = Instant::now();
        let outcome = executor.execute(&request, cancel, sink_dyn).await?;
        let wall = start.elapsed();
        let saw_ready = cancel_task.await?;

        assert!(saw_ready);
        assert_eq!(outcome.termination, ExecTermination::Cancelled);
        assert_eq!(outcome.exit_code, None);
        assert!(wall < Duration::from_secs(2));
        assert!(
            server
                .state()
                .wait_for_signal_kill(Duration::from_secs(2))
                .await
        );
        assert!(server.state().signal_term_received());
        assert!(server.state().signal_kill_received());

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_flushes_stderr_on_graceful_sigterm_without_sigkill() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("graceful_term")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path)
            .with_term_grace_timeout(Duration::from_millis(500));
        let request = build_exec_request(
            temp.path(),
            "exp_ssh_graceful_term",
            "SIFTRUN_TEST_GRACEFUL_TERM",
            30,
        )?;
        let sink = Arc::new(RecordingSink::default());
        let sink_for_wait = Arc::clone(&sink);
        let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

        let cancel = CancelToken::new();
        let trigger = cancel.clone();
        let cancel_task = tokio::spawn(async move {
            let saw_ready = sink_for_wait
                .wait_for_stdout_substring(HANG_READY_LINE, Duration::from_secs(5))
                .await;
            trigger.cancel();
            saw_ready
        });

        let start = Instant::now();
        let outcome = executor.execute(&request, cancel, sink_dyn).await?;
        let wall = start.elapsed();
        let saw_ready = cancel_task.await?;

        assert!(saw_ready);
        assert_eq!(outcome.termination, ExecTermination::Cancelled);
        assert_eq!(outcome.exit_code, None);
        assert!(wall < Duration::from_secs(2));
        assert!(sink.stderr_string().contains(GRACEFUL_TERM_STDERR_LINE));
        assert!(server.state().signal_term_received());
        assert!(!server.state().signal_kill_received());

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_rejects_relative_executable_traversal_and_allows_in_workspace_relative()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("rel_exec_guard")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);

        let escape_req = ExecRequest {
            exp_id: ExperimentId::new("exp_ssh_rel_escape")?,
            workspace_root: temp.path().to_path_buf(),
            cwd_rel: "exp_sub".to_owned(),
            command: vec!["../../outside/evil.sh".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Ssh {
                profile: "loopback".to_owned(),
            },
            timeout_secs: 15,
        };
        let escape_sink = Arc::new(RecordingSink::default());
        let escape_err = executor
            .execute(&escape_req, CancelToken::new(), escape_sink)
            .await
            .err()
            .ok_or("expected PathTraversalDenied for escaping relative SSH executable")?;
        assert_eq!(escape_err.code(), ErrorCode::PathTraversalDenied);
        assert_eq!(server.state().auth_attempts(), 0);
        assert_eq!(server.state().exec_attempts(), 0);
        assert!(server.state().last_command().is_none());

        let root_escape_req = ExecRequest {
            exp_id: ExperimentId::new("exp_ssh_root_rel_escape")?,
            workspace_root: temp.path().to_path_buf(),
            cwd_rel: ".".to_owned(),
            command: vec!["../outside.sh".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Ssh {
                profile: "loopback".to_owned(),
            },
            timeout_secs: 15,
        };
        let root_escape_sink = Arc::new(RecordingSink::default());
        let root_escape_err = executor
            .execute(&root_escape_req, CancelToken::new(), root_escape_sink)
            .await
            .err()
            .ok_or("expected PathTraversalDenied for root escaping relative SSH executable")?;
        assert_eq!(root_escape_err.code(), ErrorCode::PathTraversalDenied);
        assert_eq!(server.state().auth_attempts(), 0);
        assert_eq!(server.state().exec_attempts(), 0);
        assert!(server.state().last_command().is_none());

        let allowed_req = ExecRequest {
            exp_id: ExperimentId::new("exp_ssh_rel_allowed")?,
            workspace_root: temp.path().to_path_buf(),
            cwd_rel: "exp_sub".to_owned(),
            command: vec!["./run.sh".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Ssh {
                profile: "loopback".to_owned(),
            },
            timeout_secs: 15,
        };
        let allowed_sink = Arc::new(RecordingSink::default());
        let allowed_outcome = executor
            .execute(&allowed_req, CancelToken::new(), allowed_sink.clone())
            .await?;
        assert_eq!(allowed_outcome.termination, ExecTermination::Completed);
        assert_eq!(allowed_outcome.exit_code, Some(0));
        assert_eq!(allowed_sink.stdout_string(), "relative-exec-ok\n");
        assert!(allowed_sink.stderr_string().is_empty());
        assert_eq!(server.state().exec_attempts(), 1);
        let allowed_cmd = server
            .state()
            .last_command()
            .ok_or("expected server to record allowed relative executable command")?;
        assert!(allowed_cmd.contains("cd -- '/workspace/remote/exp_sub'"));
        assert!(allowed_cmd.ends_with("&& exec -- './run.sh'"));

        let sibling_req = ExecRequest {
            exp_id: ExperimentId::new("exp_ssh_rel_sibling")?,
            workspace_root: temp.path().to_path_buf(),
            cwd_rel: "exp_sub".to_owned(),
            command: vec![
                "../shared/run.sh".to_owned(),
                "SIFTRUN_TEST_STREAM_OK".to_owned(),
            ],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Ssh {
                profile: "loopback".to_owned(),
            },
            timeout_secs: 15,
        };
        let sibling_sink = Arc::new(RecordingSink::default());
        let sibling_outcome = executor
            .execute(&sibling_req, CancelToken::new(), sibling_sink.clone())
            .await?;
        assert_eq!(sibling_outcome.termination, ExecTermination::Completed);
        assert_eq!(sibling_outcome.exit_code, Some(0));
        assert_eq!(server.state().exec_attempts(), 2);
        let sibling_cmd = server
            .state()
            .last_command()
            .ok_or("expected server to record sibling relative executable command")?;
        assert!(sibling_cmd.contains("cd -- '/workspace/remote/exp_sub'"));
        assert!(sibling_cmd.ends_with("&& exec -- '../shared/run.sh' 'SIFTRUN_TEST_STREAM_OK'"));

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_loopback_sends_channel_eof_immediately_after_exec() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("stdin_eof")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();

    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;
        let executor = build_executor(server.port(), key_path, known_hosts_path);
        let request = build_exec_request(
            temp.path(),
            "exp_ssh_stdin_eof",
            "SIFTRUN_TEST_WAIT_STDIN_EOF",
            5,
        )?;
        let sink = Arc::new(RecordingSink::default());
        let sink_dyn: Arc<dyn LogStreamSink> = sink.clone();

        let start = Instant::now();
        let outcome = executor
            .execute(&request, CancelToken::new(), sink_dyn)
            .await?;
        let wall = start.elapsed();

        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(0));
        assert_eq!(sink.stdout_string(), STDIN_EOF_OBSERVED_LINE);
        assert!(sink.stderr_string().is_empty());
        assert_eq!(server.state().channel_eof_count(), 1);
        assert!(wall < Duration::from_secs(3));

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_remote_command_runner_enforces_rpc_cap_and_drives_slurm_executor_new_ssh()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("slurm_ssh_runner")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();
    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;

        let slurm_profile = SlurmProfileConfig {
            ssh: SshProfileConfig {
                host: "127.0.0.1".to_owned(),
                port: server.port(),
                user: TEST_SSH_USER.to_owned(),
                key_path: key_path.clone(),
                known_hosts_path: known_hosts_path.clone(),
                remote_workdir: "/workspace/remote".to_owned(),
            },
            partition: Some("gpu".to_owned()),
            qos: None,
            account: None,
            default_time_limit_mins: Some(30),
            extra_sbatch_args: Vec::new(),
        };

        let runner = SshRemoteCommandRunner::new();
        let rpc_out = runner
            .run_remote(
                &slurm_profile,
                "SIFTRUN_TEST_OVERSIZED_RPC",
                Duration::from_secs(10),
                &CancelToken::new(),
            )
            .await?;
        assert_eq!(rpc_out.exit_code, 0);
        assert_eq!(rpc_out.stdout.len(), MAX_SLURM_RPC_BYTES);
        assert!(rpc_out.stdout_truncated);
        assert_eq!(rpc_out.stderr, "oversized-err\n");
        assert!(!rpc_out.stderr_truncated);

        let mut profiles = BTreeMap::new();
        profiles.insert("hpc".to_owned(), slurm_profile);
        let executor = SlurmExecutor::new_ssh(profiles, Arc::new(KnownHostsFileVerifier))
            .with_poll_intervals(Duration::from_millis(5), Duration::from_millis(10));

        let req = ExecRequest {
            exp_id: ExperimentId::new("exp_slurm_ssh_e2e")?,
            workspace_root: temp.path().to_path_buf(),
            cwd_rel: ".".to_owned(),
            command: vec!["python3".to_owned(), "train.py".to_owned()],
            env: BTreeMap::new(),
            target: ExecTargetSpec::Slurm {
                profile: "hpc".to_owned(),
                gpus: Some(1),
                time_limit_mins: Some(15),
            },
            timeout_secs: 15,
        };
        let sink = Arc::new(RecordingSink::default());
        let outcome = executor
            .execute(&req, CancelToken::new(), sink.clone())
            .await?;
        assert_eq!(outcome.termination, ExecTermination::Completed);
        assert_eq!(outcome.exit_code, Some(0));
        assert_eq!(sink.stdout_string(), "ssh-slurm-output\n");

        let hang_cancel = CancelToken::new();
        let hang_trigger = hang_cancel.clone();
        let runner_cancel =
            SshRemoteCommandRunner::new().with_term_grace_timeout(Duration::from_millis(80));
        let slurm_profile_for_cancel = executor
            .profile("hpc")
            .ok_or("expected hpc slurm profile")?
            .clone();
        let cancel_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            hang_trigger.cancel();
        });
        let cancel_err = runner_cancel
            .run_remote(
                &slurm_profile_for_cancel,
                "SIFTRUN_TEST_HANG",
                Duration::from_secs(15),
                &hang_cancel,
            )
            .await
            .err()
            .ok_or("expected cancelled remote ssh rpc to return error")?;
        cancel_task.await?;
        assert_eq!(cancel_err.code(), ErrorCode::ExecutionFailure);
        assert!(
            server
                .state()
                .wait_for_signal_kill(Duration::from_secs(3))
                .await
        );
        assert!(server.state().signal_term_received());

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn ssh_remote_command_runner_duration_max_and_raw_utf8_bytes_do_not_panic_or_corrupt()
-> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let temp = TempDirGuard::new("slurm_ssh_dur_max")?;

    let server_key = deterministic_ed25519_key(SERVER_HOST_KEY_SEED);
    let server_pub = server_key.public_key().clone();
    let client_key = deterministic_ed25519_key(AUTHORIZED_CLIENT_KEY_SEED);
    let client_pub = client_key.public_key().clone();
    let key_path = write_private_key_file(temp.path(), "client_id_ed25519", &client_key)?;

    rt.block_on(async {
        let server = LoopbackServer::start(server_key, client_pub).await?;
        let known_hosts_path =
            write_known_hosts_entry(temp.path(), "known_hosts", server.port(), &server_pub)?;

        let slurm_profile = SlurmProfileConfig {
            ssh: SshProfileConfig {
                host: "127.0.0.1".to_owned(),
                port: server.port(),
                user: TEST_SSH_USER.to_owned(),
                key_path,
                known_hosts_path,
                remote_workdir: "/workspace/remote".to_owned(),
            },
            partition: Some("gpu".to_owned()),
            qos: None,
            account: None,
            default_time_limit_mins: Some(30),
            extra_sbatch_args: Vec::new(),
        };

        let runner = SshRemoteCommandRunner::new()
            .with_connect_timeout(Duration::MAX)
            .with_term_grace_timeout(Duration::MAX);

        let split_out = runner
            .run_remote(
                &slurm_profile,
                "SIFTRUN_TEST_SPLIT_UTF8_BYTES",
                Duration::MAX,
                &CancelToken::new(),
            )
            .await?;
        assert_eq!(split_out.exit_code, 0);
        assert_eq!(split_out.stdout_bytes, vec![b'A', b'A', b'A', 0xC3]);
        assert_eq!(split_out.raw_stdout().len(), 4);
        assert!(!split_out.stdout_truncated);

        let cancel = CancelToken::new();
        let trigger = cancel.clone();
        let cancel_runner = SshRemoteCommandRunner::new()
            .with_connect_timeout(Duration::MAX)
            .with_term_grace_timeout(Duration::from_millis(50));
        let cancel_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            trigger.cancel();
        });
        let cancel_err = cancel_runner
            .run_remote(&slurm_profile, "SIFTRUN_TEST_HANG", Duration::MAX, &cancel)
            .await
            .err()
            .ok_or("expected cancelled rpc with Duration::MAX timeout to error cleanly")?;
        cancel_task.await?;
        assert_eq!(cancel_err.code(), ErrorCode::ExecutionFailure);

        server.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}
