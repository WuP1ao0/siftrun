use std::ffi::OsString;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::future::Future;
use std::hash::{BuildHasher, RandomState};
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use siftrun_core::{
    AssetCacheRecord, AssetMapping, AssetMappingMode, Clock, CoreError,
    DEFAULT_PREFETCH_TIMEOUT_SECS, ExperimentStore, MAX_ASSET_COPY_BYTES, MAX_ID_LEN,
    MAX_TIMEOUT_SECS, Sha256, sha256_hex, truncate_utf8_bytes, validate_asset_url,
    validate_relative_path,
};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};

pub const DEFAULT_ASSET_FILENAME: &str = "asset.bin";
pub const MAX_DOWNLOAD_PIPE_BYTES: usize = 65_536;
pub const MAX_LOCK_FILE_BYTES: usize = 4_096;
pub const DEFAULT_DOWNLOAD_LOCK_WAIT_SECS: u64 = 30;

const STREAM_IO_BUFFER_BYTES: usize = 65_536;
const DRAIN_SCRATCH_BYTES: usize = 4_096;
const MAX_LOCK_READ_BYTES: u64 = (MAX_LOCK_FILE_BYTES as u64) + 1;
const MAX_FILENAME_LEN: usize = 128;
const MAX_ERROR_MESSAGE_BYTES: usize = 2_048;
const MAX_TEMP_ALLOC_ATTEMPTS: usize = 32;
const MAX_FS_CONTENTION_ATTEMPTS: usize = 12;
const FS_CONTENTION_RETRY_DELAY: Duration = Duration::from_millis(2);
const DEFAULT_LOCK_POLL_INTERVAL: Duration = Duration::from_millis(25);
const MIN_LOCK_POLL_INTERVAL: Duration = Duration::from_millis(1);
const MAX_LOCK_POLL_INTERVAL: Duration = Duration::from_secs(1);
const RECLAIM_GUARD_SUFFIX: &str = ".reclaim";
const RECLAIM_GUARD_TTL: Duration = Duration::from_secs(5);
const PIPE_DRAIN_GRACE: Duration = Duration::from_secs(2);
const PIPE_TIMEOUT_GRACE: Duration = Duration::from_millis(250);
const CORRUPT_LOCK_RECLAIM_CAP: Duration = Duration::from_secs(30);
const HUGGINGFACE_HOST: &str = "huggingface.co";
const RESERVED_WINDOWS_NAMES: [&str; 22] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

#[cfg(windows)]
const WINDOWS_CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
const WINDOWS_MAX_PATH_UTF16: usize = 260;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum HfTokenSource {
    #[default]
    ProcessEnv,
    Explicit(Option<String>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetCacheConfig {
    pub cache_root_override: Option<PathBuf>,
    pub download_timeout: Duration,
    pub lock_ttl: Duration,
    pub lock_wait_timeout: Duration,
    pub lock_poll_interval: Duration,
    pub max_copy_bytes: u64,
    pub hf_token_source: HfTokenSource,
}

impl Default for AssetCacheConfig {
    fn default() -> Self {
        Self {
            cache_root_override: None,
            download_timeout: Duration::from_secs(DEFAULT_PREFETCH_TIMEOUT_SECS),
            lock_ttl: Duration::from_secs(DEFAULT_PREFETCH_TIMEOUT_SECS),
            lock_wait_timeout: Duration::from_secs(DEFAULT_DOWNLOAD_LOCK_WAIT_SECS),
            lock_poll_interval: DEFAULT_LOCK_POLL_INTERVAL,
            max_copy_bytes: MAX_ASSET_COPY_BYTES,
            hf_token_source: HfTokenSource::ProcessEnv,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetPrefetchRequest {
    pub asset_id: String,
    pub url: String,
    pub expected_sha256: Option<String>,
    pub filename_override: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DownloadLockRecord {
    pub pid: u32,
    pub url_sha256: String,
    pub token: String,
    pub acquired_at_ms: i64,
    pub expires_at_ms: i64,
}

#[derive(Clone, PartialEq, Eq)]
pub struct AssetDownloadRequest {
    pub url: String,
    pub part_path: PathBuf,
    pub timeout: Duration,
    pub bearer_token: Option<String>,
}

impl fmt::Debug for AssetDownloadRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AssetDownloadRequest")
            .field("url", &self.url)
            .field("part_path", &self.part_path)
            .field("timeout", &self.timeout)
            .field(
                "bearer_token",
                &self.bearer_token.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedBlob {
    pub sha256: String,
    pub size_bytes: u64,
    pub canon_path: PathBuf,
    pub canon_cache_root: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetPrefetchOutcome {
    pub record: AssetCacheRecord,
    pub mapping: AssetMapping,
    pub cache_hit: bool,
}

pub trait AssetDownloader: Send + Sync {
    fn download<'a>(
        &'a self,
        request: &'a AssetDownloadRequest,
    ) -> Pin<Box<dyn Future<Output = Result<(), CoreError>> + Send + 'a>>;
}

pub trait LinkStrategy: Send + Sync {
    fn create_symlink(&self, src_blob: &Path, dst_path: &Path) -> std::io::Result<()>;
    fn create_hardlink(&self, src_blob: &Path, dst_path: &Path) -> std::io::Result<()>;
    fn copy_bounded(
        &self,
        src_blob: &Path,
        dst_path: &Path,
        max_bytes: u64,
    ) -> Result<u64, CoreError>;
}

#[derive(Debug, Clone)]
struct DownloaderProgram {
    program: OsString,
    prefix_args: Vec<OsString>,
}

impl DownloaderProgram {
    fn from_binary(binary: impl Into<OsString>) -> Self {
        Self {
            program: binary.into(),
            prefix_args: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SystemCurlDownloader {
    curl: DownloaderProgram,
    wget: DownloaderProgram,
}

impl Default for SystemCurlDownloader {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemCurlDownloader {
    pub fn new() -> Self {
        Self {
            curl: DownloaderProgram::from_binary("curl"),
            wget: DownloaderProgram::from_binary("wget"),
        }
    }

    pub fn with_binaries(curl_bin: impl Into<OsString>, wget_bin: impl Into<OsString>) -> Self {
        Self {
            curl: DownloaderProgram::from_binary(curl_bin),
            wget: DownloaderProgram::from_binary(wget_bin),
        }
    }

    #[cfg(test)]
    fn with_command_specs(curl_cmd: Vec<OsString>, wget_cmd: Vec<OsString>) -> Self {
        fn into_program(mut args: Vec<OsString>, fallback: &str) -> DownloaderProgram {
            if args.is_empty() {
                return DownloaderProgram::from_binary(fallback);
            }
            let program = args.remove(0);
            DownloaderProgram {
                program,
                prefix_args: args,
            }
        }
        Self {
            curl: into_program(curl_cmd, "curl"),
            wget: into_program(wget_cmd, "wget"),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SystemLinkStrategy;

#[derive(Debug, Clone, Default)]
struct CacheEnvVars {
    siftrun_cache_dir: Option<PathBuf>,
    xdg_cache_home: Option<PathBuf>,
    home: Option<PathBuf>,
    local_app_data: Option<PathBuf>,
}

impl CacheEnvVars {
    fn from_process_env() -> Self {
        Self {
            siftrun_cache_dir: non_empty_env_path("SIFTRUN_CACHE_DIR"),
            xdg_cache_home: non_empty_env_path("XDG_CACHE_HOME"),
            home: non_empty_env_path("HOME"),
            local_app_data: non_empty_env_path("LOCALAPPDATA"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedCacheRoot {
    path: PathBuf,
    is_workspace_fallback: bool,
}

struct CacheLayout {
    canon_root: PathBuf,
    canon_sha256_dir: PathBuf,
    canon_locks_dir: PathBuf,
    canon_tmp_dir: PathBuf,
}

enum CachedBlobState {
    Missing,
    Valid(VerifiedBlob),
    Corrupt(PathBuf),
}

enum LockFileState {
    Missing,
    Active,
    FreshUnreadable,
    Reclaimable,
}

struct BoundedLockRead {
    bytes: Vec<u8>,
    modified: Option<SystemTime>,
}

struct ReclaimGuard {
    path: PathBuf,
}

impl Drop for ReclaimGuard {
    fn drop(&mut self) {
        let _ = remove_file_if_exists(&self.path);
    }
}

struct StaleFileCleanup {
    path: PathBuf,
}

impl Drop for StaleFileCleanup {
    fn drop(&mut self) {
        let _ = remove_file_if_exists(&self.path);
    }
}

#[derive(Debug)]
pub struct DownloadLockGuard {
    lock_path: PathBuf,
    locks_dir: PathBuf,
    record: DownloadLockRecord,
    nonce: AtomicU64,
    released: bool,
}

impl DownloadLockGuard {
    pub fn record(&self) -> &DownloadLockRecord {
        &self.record
    }

    pub fn lock_path(&self) -> &Path {
        self.lock_path.as_path()
    }

    pub fn release(mut self) -> Result<bool, CoreError> {
        self.release_owned()
    }

    fn release_owned(&mut self) -> Result<bool, CoreError> {
        if self.released {
            return Ok(false);
        }
        self.released = true;

        if !check_regular_lock_file_or_absent(&self.lock_path)? {
            return Ok(false);
        }
        let Some(_reclaim_guard) =
            acquire_reclaim_guard_with_retry(&self.locks_dir, &self.lock_path, &self.nonce)?
        else {
            return Ok(false);
        };
        let Some(read) = read_bounded_lock_file(&self.lock_path)? else {
            return Ok(false);
        };
        let Some(existing) = parse_valid_lock_record(&read.bytes) else {
            return Ok(false);
        };
        if existing.token != self.record.token
            || existing.url_sha256 != self.record.url_sha256
            || existing.pid != self.record.pid
        {
            return Ok(false);
        }
        rename_lock_to_stale_and_remove(&self.locks_dir, &self.lock_path, &self.nonce)
    }
}

impl Drop for DownloadLockGuard {
    fn drop(&mut self) {
        let _ = self.release_owned();
    }
}

#[derive(Debug)]
pub struct AssetCacheManager {
    config: AssetCacheConfig,
    nonce: AtomicU64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DownloaderInvocation {
    args: Vec<OsString>,
    stdin_payload: Option<String>,
}

enum SpawnAttempt {
    NotFound,
    Finished,
}

fn io_storage_error(context: &str, err: std::io::Error) -> CoreError {
    CoreError::StorageFailure(format!("{context}: {err}"))
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    let raw = std::env::var_os(key)?;
    if raw.is_empty() {
        return None;
    }
    if let Some(text) = raw.to_str()
        && text.trim().is_empty()
    {
        return None;
    }
    Some(PathBuf::from(raw))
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
fn is_transient_fs_contention(err: &std::io::Error) -> bool {
    err.kind() == ErrorKind::PermissionDenied || matches!(err.raw_os_error(), Some(5 | 32))
}

#[cfg(not(windows))]
fn is_transient_fs_contention(err: &std::io::Error) -> bool {
    err.kind() == ErrorKind::PermissionDenied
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

#[cfg(unix)]
fn set_file_readonly(path: &Path) -> Result<(), CoreError> {
    use std::os::unix::fs::PermissionsExt as _;

    let perms = std::fs::Permissions::from_mode(0o444);
    std::fs::set_permissions(path, perms)
        .map_err(|err| io_storage_error("set asset blob read-only permissions", err))
}

#[cfg(not(unix))]
fn set_file_readonly(path: &Path) -> Result<(), CoreError> {
    let mut perms = std::fs::symlink_metadata(path)
        .map_err(|err| io_storage_error("stat asset blob for read-only permissions", err))?
        .permissions();
    perms.set_readonly(true);
    std::fs::set_permissions(path, perms)
        .map_err(|err| io_storage_error("set asset blob read-only attribute", err))
}

#[cfg(unix)]
fn set_file_writable_best_effort(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;

    let perms = std::fs::Permissions::from_mode(0o644);
    let _ = std::fs::set_permissions(path, perms);
}

#[cfg(not(unix))]
fn set_file_writable_best_effort(path: &Path) {
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        let mut perms = meta.permissions();
        if perms.readonly() {
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            let _ = std::fs::set_permissions(path, perms);
        }
    }
}

#[cfg(unix)]
fn create_file_symlink(src_blob: &Path, dst_path: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(src_blob, dst_path)
}

#[cfg(windows)]
fn create_file_symlink(src_blob: &Path, dst_path: &Path) -> std::io::Result<()> {
    let clean_src = strip_windows_verbatim_prefix(src_blob);
    std::os::windows::fs::symlink_file(&clean_src, dst_path)
}

#[cfg(not(any(unix, windows)))]
fn create_file_symlink(_src_blob: &Path, _dst_path: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        ErrorKind::Unsupported,
        "file symlinks are unsupported on this platform",
    ))
}

fn clamp_download_timeout(timeout: Duration) -> Duration {
    if timeout.is_zero() {
        Duration::from_secs(DEFAULT_PREFETCH_TIMEOUT_SECS)
    } else {
        timeout.min(Duration::from_secs(MAX_TIMEOUT_SECS))
    }
}

fn clamp_lock_ttl(ttl: Duration) -> Duration {
    if ttl.is_zero() {
        Duration::from_secs(DEFAULT_PREFETCH_TIMEOUT_SECS)
    } else {
        ttl.min(Duration::from_secs(MAX_TIMEOUT_SECS))
    }
}

fn clamp_lock_wait_timeout(wait_timeout: Duration) -> Duration {
    wait_timeout.min(Duration::from_secs(MAX_TIMEOUT_SECS))
}

fn clamp_lock_poll_interval(interval: Duration) -> Duration {
    if interval.is_zero() {
        DEFAULT_LOCK_POLL_INTERVAL
    } else {
        interval.clamp(MIN_LOCK_POLL_INTERVAL, MAX_LOCK_POLL_INTERVAL)
    }
}

fn bounded_std_deadline(timeout: Duration) -> Option<Instant> {
    let clamped = timeout.min(Duration::from_secs(MAX_TIMEOUT_SECS));
    Instant::now().checked_add(clamped)
}

fn bounded_tokio_deadline(timeout: Duration) -> Option<tokio::time::Instant> {
    let clamped = timeout.min(Duration::from_secs(MAX_TIMEOUT_SECS));
    tokio::time::Instant::now().checked_add(clamped)
}

fn resolve_shared_cache_root_with_env(
    workspace_root: &Path,
    override_dir: Option<&Path>,
    env: &CacheEnvVars,
    is_windows: bool,
) -> Result<ResolvedCacheRoot, CoreError> {
    if let Some(dir) = override_dir {
        if dir.as_os_str().is_empty() {
            return Err(CoreError::InvalidInput(
                "cache_root_override must not be empty".to_owned(),
            ));
        }
        return Ok(ResolvedCacheRoot {
            path: dir.to_path_buf(),
            is_workspace_fallback: false,
        });
    }
    if let Some(ref dir) = env.siftrun_cache_dir {
        return Ok(ResolvedCacheRoot {
            path: dir.clone(),
            is_workspace_fallback: false,
        });
    }
    if is_windows {
        if let Some(ref local_app_data) = env.local_app_data {
            return Ok(ResolvedCacheRoot {
                path: local_app_data.join("siftrun").join("cache"),
                is_workspace_fallback: false,
            });
        }
    } else if let Some(ref xdg_cache_home) = env.xdg_cache_home {
        return Ok(ResolvedCacheRoot {
            path: xdg_cache_home.join("siftrun"),
            is_workspace_fallback: false,
        });
    } else if let Some(ref home) = env.home {
        return Ok(ResolvedCacheRoot {
            path: home.join(".cache").join("siftrun"),
            is_workspace_fallback: false,
        });
    }
    Ok(ResolvedCacheRoot {
        path: workspace_root.join(".siftrun").join("cache"),
        is_workspace_fallback: true,
    })
}

pub fn resolve_shared_cache_root(
    workspace_root: &Path,
    override_dir: Option<&Path>,
) -> Result<PathBuf, CoreError> {
    let env = CacheEnvVars::from_process_env();
    let resolved =
        resolve_shared_cache_root_with_env(workspace_root, override_dir, &env, cfg!(windows))?;
    Ok(resolved.path)
}

pub fn validate_sha256_hex(raw: &str) -> Result<String, CoreError> {
    if raw.len() != 64 || !raw.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(CoreError::InvalidInput(
            "expected_sha256 must be exactly 64 ASCII hex characters".to_owned(),
        ));
    }
    Ok(raw.to_ascii_lowercase())
}

fn is_reserved_windows_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name);
    RESERVED_WINDOWS_NAMES
        .iter()
        .any(|reserved| stem.eq_ignore_ascii_case(reserved))
}

pub fn validate_asset_id(raw: &str) -> Result<String, CoreError> {
    if raw.is_empty() {
        return Err(CoreError::InvalidInput(
            "asset_id must not be empty".to_owned(),
        ));
    }
    if raw.len() > MAX_ID_LEN {
        return Err(CoreError::InvalidInput(format!(
            "asset_id length {} exceeds limit {MAX_ID_LEN}",
            raw.len()
        )));
    }
    if raw == "."
        || raw == ".."
        || raw.contains("..")
        || raw.contains('/')
        || raw.contains('\\')
        || raw.contains('\0')
    {
        return Err(CoreError::PathTraversalDenied(
            "asset_id contains forbidden path traversal sequence".to_owned(),
        ));
    }
    if raw.starts_with('.') || raw.ends_with('.') {
        return Err(CoreError::InvalidInput(
            "asset_id must not start or end with '.'".to_owned(),
        ));
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    {
        return Err(CoreError::InvalidInput(
            "asset_id must contain only [A-Za-z0-9_.-]".to_owned(),
        ));
    }
    if is_reserved_windows_name(raw) {
        return Err(CoreError::InvalidInput(format!(
            "asset_id uses a reserved filename: {raw}"
        )));
    }
    Ok(raw.to_owned())
}

fn validate_single_filename(candidate: &str) -> Result<String, CoreError> {
    if candidate.is_empty()
        || candidate == "."
        || candidate == ".."
        || candidate.contains('/')
        || candidate.contains('\\')
        || candidate.contains('\0')
        || candidate.contains("..")
    {
        return Err(CoreError::PathTraversalDenied(
            "asset filename contains forbidden path sequence".to_owned(),
        ));
    }
    if candidate.len() > MAX_FILENAME_LEN {
        return Err(CoreError::InvalidInput(format!(
            "asset filename exceeds limit {MAX_FILENAME_LEN}"
        )));
    }
    if candidate.starts_with('.')
        || candidate.ends_with('.')
        || candidate.chars().any(char::is_control)
        || is_reserved_windows_name(candidate)
    {
        return Err(CoreError::InvalidInput(
            "asset filename contains disallowed characters or reserved name".to_owned(),
        ));
    }
    if !candidate
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(CoreError::InvalidInput(
            "asset filename must contain only safe ASCII characters".to_owned(),
        ));
    }
    let normalized = validate_relative_path(candidate)?;
    if normalized != candidate
        || normalized == "."
        || normalized.contains('/')
        || normalized.contains('\\')
    {
        return Err(CoreError::PathTraversalDenied(
            "asset filename failed relative path validation".to_owned(),
        ));
    }
    let mut comps = Path::new(&normalized).components();
    if !matches!(comps.next(), Some(Component::Normal(_))) || comps.next().is_some() {
        return Err(CoreError::PathTraversalDenied(
            "asset filename must be a single path component".to_owned(),
        ));
    }
    Ok(normalized)
}

pub fn derive_safe_filename(normalized_url: &str) -> String {
    let after_scheme = if normalized_url.len() >= 8
        && normalized_url.as_bytes()[..8].eq_ignore_ascii_case(b"https://")
    {
        &normalized_url[8..]
    } else if normalized_url.len() >= 7
        && normalized_url.as_bytes()[..7].eq_ignore_ascii_case(b"http://")
    {
        &normalized_url[7..]
    } else {
        return DEFAULT_ASSET_FILENAME.to_owned();
    };

    let Some(slash_idx) = after_scheme.find('/') else {
        return DEFAULT_ASSET_FILENAME.to_owned();
    };
    let path_and_more = &after_scheme[slash_idx + 1..];
    let path_only = path_and_more
        .split(['?', '#'])
        .next()
        .unwrap_or(path_and_more);
    let raw_base = path_only.rsplit('/').next().unwrap_or("");

    if raw_base.is_empty()
        || raw_base == "."
        || raw_base == ".."
        || raw_base.contains('/')
        || raw_base.contains('\\')
        || raw_base.contains('\0')
        || raw_base.contains("..")
        || raw_base.chars().any(char::is_control)
    {
        return DEFAULT_ASSET_FILENAME.to_owned();
    }

    let mut sanitized = String::with_capacity(raw_base.len().min(MAX_FILENAME_LEN));
    for ch in raw_base.chars() {
        if sanitized.len() >= MAX_FILENAME_LEN {
            break;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            sanitized.push(ch);
        } else {
            sanitized.push('_');
        }
    }
    while sanitized.ends_with('.') {
        sanitized.pop();
    }

    match validate_single_filename(&sanitized) {
        Ok(valid) => valid,
        Err(_) => DEFAULT_ASSET_FILENAME.to_owned(),
    }
}

pub fn should_attach_hf_token(url: &str) -> bool {
    if url.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return false;
    }
    if url.len() < 8 || !url.as_bytes()[..8].eq_ignore_ascii_case(b"https://") {
        return false;
    }
    let rest = &url[8..];
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty()
        || authority.contains('@')
        || authority.starts_with('[')
        || authority.contains('\\')
    {
        return false;
    }
    let (host, port_opt) = match authority.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (authority, None),
    };
    if let Some(port_str) = port_opt {
        let Ok(port) = port_str.parse::<u16>() else {
            return false;
        };
        if port != 443 {
            return false;
        }
    }
    host.eq_ignore_ascii_case(HUGGINGFACE_HOST)
}

fn is_valid_hf_token_byte(byte: u8) -> bool {
    byte.is_ascii_graphic() && !matches!(byte, b'"' | b'\\' | b'\'' | b';' | b',')
}

fn validate_hf_token(token: &str) -> Result<&str, CoreError> {
    if token.is_empty() {
        return Err(CoreError::InvalidInput(
            "HF_TOKEN must not be empty".to_owned(),
        ));
    }
    if !token.bytes().all(is_valid_hf_token_byte) {
        return Err(CoreError::InvalidInput(
            "HF_TOKEN contains disallowed characters".to_owned(),
        ));
    }
    Ok(token)
}

fn resolve_hf_token_for_url(
    normalized_url: &str,
    source: &HfTokenSource,
) -> Result<Option<String>, CoreError> {
    if !should_attach_hf_token(normalized_url) {
        return Ok(None);
    }
    let raw = match source {
        HfTokenSource::ProcessEnv => std::env::var("HF_TOKEN").ok(),
        HfTokenSource::Explicit(val) => val.clone(),
    };
    let Some(token) = raw else {
        return Ok(None);
    };
    let valid = validate_hf_token(&token)?;
    Ok(Some(valid.to_owned()))
}

fn escape_curl_config_value(raw: &str) -> String {
    let mut escaped = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            other => escaped.push(other),
        }
    }
    escaped
}

fn format_curl_auth_config(token: &str) -> Result<String, CoreError> {
    let valid = validate_hf_token(token)?;
    Ok(format!("header = \"Authorization: Bearer {valid}\"\n"))
}

fn build_curl_invocation(
    url: &str,
    part_path: &Path,
    timeout: Duration,
    bearer_token: Option<&str>,
) -> Result<DownloaderInvocation, CoreError> {
    let clamped = clamp_download_timeout(timeout);
    let max_time_secs = clamped.as_secs().max(1).to_string();
    let is_https = url.len() >= 8 && url.as_bytes()[..8].eq_ignore_ascii_case(b"https://");
    let proto_redir = if is_https { "=https" } else { "=http,https" };
    let mut args = vec![
        OsString::from("--globoff"),
        OsString::from("--proto"),
        OsString::from("=http,https"),
        OsString::from("--proto-redir"),
        OsString::from(proto_redir),
        OsString::from("--location"),
        OsString::from("--fail"),
        OsString::from("--silent"),
        OsString::from("--show-error"),
        OsString::from("--retry"),
        OsString::from("3"),
        OsString::from("--continue-at"),
        OsString::from("-"),
        OsString::from("--max-time"),
        OsString::from(max_time_secs),
    ];
    let stdin_payload = if should_attach_hf_token(url)
        && let Some(token) = bearer_token
    {
        let valid = validate_hf_token(token)?;
        args.push(OsString::from("--config"));
        args.push(OsString::from("-"));
        Some(format_curl_auth_config(valid)?)
    } else {
        None
    };
    args.push(OsString::from("--output"));
    args.push(strip_windows_verbatim_prefix(part_path).into_os_string());
    args.push(OsString::from("--"));
    args.push(OsString::from(url));
    Ok(DownloaderInvocation {
        args,
        stdin_payload,
    })
}

fn build_wget_invocation(
    url: &str,
    part_path: &Path,
    timeout: Duration,
    bearer_token: Option<&str>,
) -> Result<DownloaderInvocation, CoreError> {
    if should_attach_hf_token(url) && bearer_token.is_some() {
        return Err(CoreError::ExecutionFailure(
            "asset_downloader_unavailable: curl is required for authenticated HuggingFace downloads; refusing insecure wget fallback"
                .to_owned(),
        ));
    }
    let clamped = clamp_download_timeout(timeout);
    let timeout_secs = clamped.as_secs().max(1);
    let args = vec![
        OsString::from("--no-verbose"),
        OsString::from("--tries=3"),
        OsString::from(format!("--timeout={timeout_secs}")),
        OsString::from("-c"),
        OsString::from("-O"),
        strip_windows_verbatim_prefix(part_path).into_os_string(),
        OsString::from("--"),
        OsString::from(url),
    ];
    Ok(DownloaderInvocation {
        args,
        stdin_payload: None,
    })
}

fn redact_bearer_headers(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let needle = "bearer ";
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    while cursor < input.len() {
        let Some(rel_idx) = lower[cursor..].find(needle) else {
            out.push_str(&input[cursor..]);
            break;
        };
        let match_start = cursor + rel_idx;
        let token_start = match_start + needle.len();
        out.push_str(&input[cursor..token_start]);
        out.push_str("[REDACTED]");
        let mut token_end = token_start;
        let mut chars = input[token_start..].char_indices().peekable();
        while let Some((offset, ch)) = chars.next() {
            if ch == '\\' {
                if let Some((next_offset, next_ch)) = chars.next() {
                    token_end = token_start + next_offset + next_ch.len_utf8();
                    continue;
                }
                token_end = token_start + offset + ch.len_utf8();
                break;
            }
            if ch.is_whitespace() || matches!(ch, '"' | '\'' | ';' | ',' | ')' | ']') {
                token_end = token_start + offset;
                break;
            }
            token_end = token_start + offset + ch.len_utf8();
        }
        cursor = token_end;
    }
    out
}

fn redact_secrets(text: &str, token: Option<&str>) -> String {
    let mut out = text.to_owned();
    if let Some(secret) = token.filter(|t| !t.is_empty()) {
        let escaped = escape_curl_config_value(secret);
        if escaped != secret {
            out = out.replace(&escaped, "[REDACTED]");
        }
        out = out.replace(secret, "[REDACTED]");
        let trimmed = secret.trim();
        if !trimmed.is_empty() && trimmed != secret {
            let trimmed_escaped = escape_curl_config_value(trimmed);
            if trimmed_escaped != trimmed {
                out = out.replace(&trimmed_escaped, "[REDACTED]");
            }
            out = out.replace(trimmed, "[REDACTED]");
        }
    }
    redact_bearer_headers(&out)
}

fn redact_core_error(err: CoreError, token: Option<&str>) -> CoreError {
    match err {
        CoreError::InvalidInput(msg) => CoreError::InvalidInput(redact_secrets(&msg, token)),
        CoreError::PathTraversalDenied(msg) => {
            CoreError::PathTraversalDenied(redact_secrets(&msg, token))
        }
        CoreError::NotFound(msg) => CoreError::NotFound(redact_secrets(&msg, token)),
        CoreError::InvalidStateTransition { from, to, reason } => {
            CoreError::InvalidStateTransition {
                from: redact_secrets(&from, token),
                to: redact_secrets(&to, token),
                reason: redact_secrets(&reason, token),
            }
        }
        CoreError::StorageFailure(msg) => CoreError::StorageFailure(redact_secrets(&msg, token)),
        CoreError::ExecutionFailure(msg) => {
            CoreError::ExecutionFailure(redact_secrets(&msg, token))
        }
        CoreError::ExecutionTimeout { timeout_secs } => {
            CoreError::ExecutionTimeout { timeout_secs }
        }
        CoreError::AuditorUnavailable(msg) => {
            CoreError::AuditorUnavailable(redact_secrets(&msg, token))
        }
        CoreError::EnvelopeOverflow(msg) => {
            CoreError::EnvelopeOverflow(redact_secrets(&msg, token))
        }
        CoreError::ResourceBusy(msg) => CoreError::ResourceBusy(redact_secrets(&msg, token)),
        CoreError::InternalError(msg) => CoreError::InternalError(redact_secrets(&msg, token)),
    }
}

fn sanitize_and_redact_error_snippet(raw: &[u8], token: Option<&str>, max_bytes: usize) -> String {
    if raw.is_empty() || max_bytes == 0 {
        return String::new();
    }
    let lossy = String::from_utf8_lossy(raw);
    let redacted = redact_secrets(&lossy, token);
    let mut cleaned = String::with_capacity(redacted.len().min(max_bytes));
    for ch in redacted.chars() {
        if ch == '\r' || ch == '\n' || ch == '\t' {
            cleaned.push(' ');
        } else if !ch.is_control() {
            cleaned.push(ch);
        }
    }
    let trimmed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_utf8_bytes(&trimmed, max_bytes)
}

async fn read_bounded_and_drain_async<R: AsyncRead + Unpin>(
    mut pipe: R,
    limit: usize,
) -> std::io::Result<Vec<u8>> {
    let cap = u64::try_from(limit).unwrap_or(u64::MAX);
    let mut captured = Vec::new();
    (&mut pipe).take(cap).read_to_end(&mut captured).await?;
    let mut scratch = [0u8; DRAIN_SCRATCH_BYTES];
    loop {
        match pipe.read(&mut scratch).await {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(captured)
}

async fn collect_pipe_task(
    task: Option<tokio::task::JoinHandle<std::io::Result<Vec<u8>>>>,
    grace: Duration,
) -> Vec<u8> {
    let Some(mut handle) = task else {
        return Vec::new();
    };
    match tokio::time::timeout(grace, &mut handle).await {
        Ok(Ok(Ok(bytes))) => bytes,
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

async fn run_downloader_process(
    tool_label: &str,
    program_spec: &DownloaderProgram,
    invocation: &DownloaderInvocation,
    timeout: Duration,
    secret_to_redact: Option<&str>,
) -> Result<SpawnAttempt, CoreError> {
    let clamped_timeout = clamp_download_timeout(timeout);
    let deadline = bounded_tokio_deadline(clamped_timeout);

    let mut cmd = tokio::process::Command::new(&program_spec.program);
    cmd.args(&program_spec.prefix_args)
        .args(&invocation.args)
        .kill_on_drop(true)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if invocation.stdin_payload.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(windows)]
    cmd.creation_flags(WINDOWS_CREATE_NO_WINDOW);

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(SpawnAttempt::NotFound),
        Err(err) => {
            let reason = redact_secrets(&err.to_string(), secret_to_redact);
            return Err(CoreError::ExecutionFailure(format!(
                "asset_download_spawn_failed: failed to spawn {tool_label}: {reason}"
            )));
        }
    };
    let os_pid = child.id();

    let stdout_task = child
        .stdout
        .take()
        .map(|pipe| tokio::spawn(read_bounded_and_drain_async(pipe, MAX_DOWNLOAD_PIPE_BYTES)));
    let stderr_task = child
        .stderr
        .take()
        .map(|pipe| tokio::spawn(read_bounded_and_drain_async(pipe, MAX_DOWNLOAD_PIPE_BYTES)));

    if let Some(ref payload) = invocation.stdin_payload
        && let Some(mut stdin_pipe) = child.stdin.take()
    {
        let write_timeout = match deadline {
            Some(limit) => limit.saturating_duration_since(tokio::time::Instant::now()),
            None => clamped_timeout,
        };
        let write_res = tokio::time::timeout(write_timeout, async {
            stdin_pipe.write_all(payload.as_bytes()).await?;
            stdin_pipe.shutdown().await
        })
        .await;
        drop(stdin_pipe);
        if let Ok(Err(err)) = write_res
            && err.kind() != ErrorKind::BrokenPipe
        {
            kill_and_reap_async_child(&mut child, os_pid).await;
            let _ = collect_pipe_task(stdout_task, PIPE_TIMEOUT_GRACE).await;
            let _ = collect_pipe_task(stderr_task, PIPE_TIMEOUT_GRACE).await;
            let reason = redact_secrets(&err.to_string(), secret_to_redact);
            return Err(CoreError::ExecutionFailure(format!(
                "asset_download_stdin_failed: failed to send {tool_label} config: {reason}"
            )));
        }
    }

    let remaining = match deadline {
        Some(limit) => limit.saturating_duration_since(tokio::time::Instant::now()),
        None => clamped_timeout,
    };
    let wait_res = tokio::time::timeout(remaining, child.wait()).await;
    match wait_res {
        Ok(Ok(status)) => {
            let stdout_bytes = collect_pipe_task(stdout_task, PIPE_DRAIN_GRACE).await;
            let stderr_bytes = collect_pipe_task(stderr_task, PIPE_DRAIN_GRACE).await;
            if status.success() {
                return Ok(SpawnAttempt::Finished);
            }
            let code_desc = status
                .code()
                .map_or_else(|| "signal".to_owned(), |code| code.to_string());
            let header = format!("asset_download_failed: {tool_label} exited with {code_desc}");
            let budget = MAX_ERROR_MESSAGE_BYTES.saturating_sub(header.len().saturating_add(2));
            let err_snippet = sanitize_and_redact_error_snippet(
                if !stderr_bytes.is_empty() {
                    &stderr_bytes
                } else {
                    &stdout_bytes
                },
                secret_to_redact,
                budget,
            );
            let msg = if err_snippet.is_empty() {
                truncate_utf8_bytes(&header, MAX_ERROR_MESSAGE_BYTES)
            } else {
                format!("{header}: {err_snippet}")
            };
            Err(CoreError::ExecutionFailure(msg))
        }
        Ok(Err(err)) => {
            kill_and_reap_async_child(&mut child, os_pid).await;
            let _ = collect_pipe_task(stdout_task, PIPE_TIMEOUT_GRACE).await;
            let _ = collect_pipe_task(stderr_task, PIPE_TIMEOUT_GRACE).await;
            let reason = redact_secrets(&err.to_string(), secret_to_redact);
            Err(CoreError::ExecutionFailure(format!(
                "asset_download_wait_failed: {tool_label} wait error: {reason}"
            )))
        }
        Err(_) => {
            kill_and_reap_async_child(&mut child, os_pid).await;
            let _ = collect_pipe_task(stdout_task, PIPE_TIMEOUT_GRACE).await;
            let _ = collect_pipe_task(stderr_task, PIPE_TIMEOUT_GRACE).await;
            Err(CoreError::ExecutionFailure(format!(
                "asset_download_timeout: {tool_label} timed out after {}ms",
                clamped_timeout.as_millis()
            )))
        }
    }
}

impl AssetDownloader for SystemCurlDownloader {
    fn download<'a>(
        &'a self,
        request: &'a AssetDownloadRequest,
    ) -> Pin<Box<dyn Future<Output = Result<(), CoreError>> + Send + 'a>> {
        Box::pin(async move {
            let normalized_url = validate_asset_url(&request.url)?;
            let gated_token = if should_attach_hf_token(&normalized_url) {
                match request.bearer_token.as_deref() {
                    Some(raw) => Some(validate_hf_token(raw)?),
                    None => None,
                }
            } else {
                None
            };
            let curl_inv = build_curl_invocation(
                &normalized_url,
                &request.part_path,
                request.timeout,
                gated_token,
            )?;
            match run_downloader_process(
                "curl",
                &self.curl,
                &curl_inv,
                request.timeout,
                request.bearer_token.as_deref(),
            )
            .await
            .map_err(|err| redact_core_error(err, request.bearer_token.as_deref()))?
            {
                SpawnAttempt::Finished => return Ok(()),
                SpawnAttempt::NotFound => {}
            }

            if gated_token.is_some() {
                return Err(CoreError::ExecutionFailure(
                    "asset_downloader_unavailable: curl is required for authenticated HuggingFace downloads; refusing insecure wget fallback"
                        .to_owned(),
                ));
            }

            let wget_inv =
                build_wget_invocation(&normalized_url, &request.part_path, request.timeout, None)?;
            match run_downloader_process(
                "wget",
                &self.wget,
                &wget_inv,
                request.timeout,
                request.bearer_token.as_deref(),
            )
            .await
            .map_err(|err| redact_core_error(err, request.bearer_token.as_deref()))?
            {
                SpawnAttempt::Finished => Ok(()),
                SpawnAttempt::NotFound => Err(CoreError::ExecutionFailure(
                    "asset_downloader_unavailable: neither curl nor wget was found in PATH"
                        .to_owned(),
                )),
            }
        })
    }
}

pub fn stream_sha256_file(path: &Path) -> Result<(String, u64), CoreError> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|err| io_storage_error("stat file for sha256", err))?;
    if is_symlink_or_reparse(&meta) || !meta.file_type().is_file() {
        return Err(CoreError::PathTraversalDenied(
            "hashed asset path must be a regular non-symlink file".to_owned(),
        ));
    }
    let mut file = File::open(path).map_err(|err| io_storage_error("open file for sha256", err))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; STREAM_IO_BUFFER_BYTES];
    let mut total_bytes = 0u64;
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                hasher.update(&buf[..n]);
                total_bytes = total_bytes.saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(io_storage_error("read file for sha256", err)),
        }
    }
    Ok((hasher.finalize_hex(), total_bytes))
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

fn verify_contained_directory(
    dir: &Path,
    canon_root: &Path,
    expected_depth_delta: usize,
    label: &str,
) -> Result<PathBuf, CoreError> {
    let meta = std::fs::symlink_metadata(dir)
        .map_err(|err| io_storage_error(&format!("stat {label}"), err))?;
    if is_symlink_or_reparse(&meta) {
        return Err(CoreError::PathTraversalDenied(format!(
            "{label} must not be a symlink or reparse point"
        )));
    }
    if !meta.file_type().is_dir() {
        return Err(CoreError::PathTraversalDenied(format!(
            "{label} exists but is not a directory"
        )));
    }
    let canon_dir = std::fs::canonicalize(dir).map_err(|err| {
        CoreError::PathTraversalDenied(format!("failed to canonicalize {label}: {err}"))
    })?;
    let expected_components = canon_root
        .components()
        .count()
        .saturating_add(expected_depth_delta);
    if !canon_dir.starts_with(canon_root) || canon_dir.components().count() != expected_components {
        return Err(CoreError::PathTraversalDenied(format!(
            "{label} escaped containment root"
        )));
    }
    Ok(canon_dir)
}

fn ensure_contained_subdir(
    parent: &Path,
    child_name: &str,
    canon_root: &Path,
    expected_depth_delta: usize,
    label: &str,
) -> Result<PathBuf, CoreError> {
    let dir = parent.join(child_name);
    match std::fs::symlink_metadata(&dir) {
        Ok(_) => verify_contained_directory(&dir, canon_root, expected_depth_delta, label),
        Err(err) if err.kind() == ErrorKind::NotFound => {
            match std::fs::create_dir(&dir) {
                Ok(()) => {}
                Err(create_err) if create_err.kind() == ErrorKind::AlreadyExists => {}
                Err(create_err) => {
                    return Err(io_storage_error(&format!("create {label}"), create_err));
                }
            }
            verify_contained_directory(&dir, canon_root, expected_depth_delta, label)
        }
        Err(err) => Err(io_storage_error(&format!("stat {label}"), err)),
    }
}

fn ensure_cache_root_dir(
    canon_ws_root: &Path,
    resolved: &ResolvedCacheRoot,
) -> Result<PathBuf, CoreError> {
    if resolved.is_workspace_fallback {
        let canon_siftrun = ensure_contained_subdir(
            canon_ws_root,
            ".siftrun",
            canon_ws_root,
            1,
            ".siftrun directory",
        )?;
        return ensure_contained_subdir(
            &canon_siftrun,
            "cache",
            canon_ws_root,
            2,
            ".siftrun/cache directory",
        );
    }
    match std::fs::symlink_metadata(&resolved.path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) {
                return Err(CoreError::PathTraversalDenied(
                    "cache_root must not be a symlink or reparse point".to_owned(),
                ));
            }
            if !meta.file_type().is_dir() {
                return Err(CoreError::PathTraversalDenied(
                    "cache_root exists but is not a directory".to_owned(),
                ));
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            std::fs::create_dir_all(&resolved.path)
                .map_err(|create_err| io_storage_error("create shared cache root", create_err))?;
            let meta = std::fs::symlink_metadata(&resolved.path)
                .map_err(|stat_err| io_storage_error("stat created shared cache root", stat_err))?;
            if is_symlink_or_reparse(&meta) || !meta.file_type().is_dir() {
                return Err(CoreError::PathTraversalDenied(
                    "cache_root must be a real directory".to_owned(),
                ));
            }
        }
        Err(err) => return Err(io_storage_error("stat shared cache root", err)),
    }
    std::fs::canonicalize(&resolved.path)
        .map_err(|err| io_storage_error("canonicalize shared cache root", err))
}

fn ensure_cache_layout(
    canon_ws_root: &Path,
    resolved: &ResolvedCacheRoot,
) -> Result<CacheLayout, CoreError> {
    let canon_root = ensure_cache_root_dir(canon_ws_root, resolved)?;
    ensure_cache_layout_in_root(&canon_root)
}

fn ensure_cache_layout_in_root(canon_root: &Path) -> Result<CacheLayout, CoreError> {
    let canon_assets = ensure_contained_subdir(
        canon_root,
        "assets",
        canon_root,
        1,
        "cache assets directory",
    )?;
    let canon_sha256_dir = ensure_contained_subdir(
        &canon_assets,
        "sha256",
        canon_root,
        2,
        "cache assets/sha256 directory",
    )?;
    let canon_locks_dir =
        ensure_contained_subdir(canon_root, "locks", canon_root, 1, "cache locks directory")?;
    let canon_tmp_dir =
        ensure_contained_subdir(canon_root, "tmp", canon_root, 1, "cache tmp directory")?;
    Ok(CacheLayout {
        canon_root: canon_root.to_path_buf(),
        canon_sha256_dir,
        canon_locks_dir,
        canon_tmp_dir,
    })
}

fn ensure_sha256_bucket(
    canon_cache_root: &Path,
    canon_sha256_dir: &Path,
    sha256_hex_lower: &str,
) -> Result<PathBuf, CoreError> {
    let Some(first2) = sha256_hex_lower.get(..2) else {
        return Err(CoreError::InvalidInput(
            "sha256 digest is shorter than 2 characters".to_owned(),
        ));
    };
    ensure_contained_subdir(
        canon_sha256_dir,
        first2,
        canon_cache_root,
        3,
        "cache assets/sha256 prefix directory",
    )
}

fn remove_file_if_exists(path: &Path) -> Result<(), CoreError> {
    let mut last_err: Option<std::io::Error> = None;
    for attempt in 0..MAX_FS_CONTENTION_ATTEMPTS {
        match std::fs::remove_file(path) {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
            Err(err) if is_transient_fs_contention(&err) => {
                set_file_writable_best_effort(path);
                last_err = Some(err);
                if attempt + 1 < MAX_FS_CONTENTION_ATTEMPTS {
                    std::thread::sleep(FS_CONTENTION_RETRY_DELAY);
                }
            }
            Err(err) => return Err(io_storage_error("remove cache file", err)),
        }
    }
    match last_err {
        Some(err) => Err(io_storage_error("remove cache file", err)),
        None => Ok(()),
    }
}

fn check_regular_lock_file_or_absent(path: &Path) -> Result<bool, CoreError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) {
                return Err(CoreError::PathTraversalDenied(
                    "asset download lock path must not be a symlink or reparse point".to_owned(),
                ));
            }
            if !meta.file_type().is_file() {
                return Err(CoreError::PathTraversalDenied(
                    "asset download lock path must be a regular file".to_owned(),
                ));
            }
            Ok(true)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) if is_transient_fs_contention(&err) => Ok(true),
        Err(err) => Err(io_storage_error("stat asset download lock file", err)),
    }
}

fn read_bounded_lock_file(path: &Path) -> Result<Option<BoundedLockRead>, CoreError> {
    let mut last_err: Option<std::io::Error> = None;
    for attempt in 0..MAX_FS_CONTENTION_ATTEMPTS {
        if !check_regular_lock_file_or_absent(path)? {
            return Ok(None);
        }
        let file = match File::open(path) {
            Ok(file) => file,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) if is_transient_fs_contention(&err) => {
                last_err = Some(err);
                if attempt + 1 < MAX_FS_CONTENTION_ATTEMPTS {
                    std::thread::sleep(FS_CONTENTION_RETRY_DELAY);
                }
                continue;
            }
            Err(err) => return Err(io_storage_error("open asset download lock file", err)),
        };
        let modified = file.metadata().ok().and_then(|meta| meta.modified().ok());
        let mut bytes = Vec::new();
        file.take(MAX_LOCK_READ_BYTES)
            .read_to_end(&mut bytes)
            .map_err(|err| io_storage_error("read asset download lock file", err))?;
        return Ok(Some(BoundedLockRead { bytes, modified }));
    }
    match last_err {
        Some(err) => Err(io_storage_error("open asset download lock file", err)),
        None => Ok(None),
    }
}

fn parse_valid_lock_record(bytes: &[u8]) -> Option<DownloadLockRecord> {
    if bytes.is_empty() || bytes.len() > MAX_LOCK_FILE_BYTES {
        return None;
    }
    let record: DownloadLockRecord = serde_json::from_slice(bytes).ok()?;
    if record.token.is_empty() || validate_sha256_hex(&record.url_sha256).is_err() {
        return None;
    }
    Some(record)
}

fn is_mtime_older_than(modified: Option<SystemTime>, threshold: Duration) -> bool {
    modified
        .and_then(|mtime| SystemTime::now().duration_since(mtime).ok())
        .is_some_and(|age| age >= threshold)
}

fn classify_lock_file(
    path: &Path,
    now_ms: i64,
    corrupt_reclaim_threshold: Duration,
) -> Result<LockFileState, CoreError> {
    let Some(read) = read_bounded_lock_file(path)? else {
        return Ok(LockFileState::Missing);
    };
    if let Some(record) = parse_valid_lock_record(&read.bytes) {
        if record.expires_at_ms <= now_ms {
            return Ok(LockFileState::Reclaimable);
        }
        return Ok(LockFileState::Active);
    }
    if is_mtime_older_than(read.modified, corrupt_reclaim_threshold) {
        Ok(LockFileState::Reclaimable)
    } else {
        Ok(LockFileState::FreshUnreadable)
    }
}

fn unique_sibling_path(
    dir: &Path,
    base_name: &str,
    tag: &str,
    nonce: &AtomicU64,
) -> Result<PathBuf, CoreError> {
    let pid = std::process::id();
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis());
    for _ in 0..MAX_TEMP_ALLOC_ATTEMPTS {
        let seq = nonce.fetch_add(1, Ordering::Relaxed);
        let candidate_name = format!("{base_name}.{tag}.{pid}.{ts_ms}.{seq}");
        let candidate_path = dir.join(&candidate_name);
        if candidate_path.parent() != Some(dir) {
            return Err(CoreError::PathTraversalDenied(
                "sibling temp path escaped parent directory".to_owned(),
            ));
        }
        if matches!(
            std::fs::symlink_metadata(&candidate_path),
            Err(err) if err.kind() == ErrorKind::NotFound
        ) {
            return Ok(candidate_path);
        }
    }
    Err(CoreError::StorageFailure(
        "failed to allocate unique sibling path".to_owned(),
    ))
}

fn reclaim_guard_path(locks_dir: &Path, lock_path: &Path) -> Result<PathBuf, CoreError> {
    let lock_name = lock_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            CoreError::PathTraversalDenied("download lock filename invalid".to_owned())
        })?;
    let guard_name = format!("{lock_name}{RECLAIM_GUARD_SUFFIX}");
    let guard_path = locks_dir.join(&guard_name);
    if guard_path.parent() != Some(locks_dir) {
        return Err(CoreError::PathTraversalDenied(
            "download lock reclaim guard escaped locks directory".to_owned(),
        ));
    }
    Ok(guard_path)
}

fn try_acquire_reclaim_guard(
    locks_dir: &Path,
    lock_path: &Path,
    nonce: &AtomicU64,
) -> Result<Option<ReclaimGuard>, CoreError> {
    let guard_path = reclaim_guard_path(locks_dir, lock_path)?;
    let guard_name = guard_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            CoreError::PathTraversalDenied(
                "download lock reclaim guard filename invalid".to_owned(),
            )
        })?;
    for retry in 0..2 {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&guard_path)
        {
            Ok(file) => {
                drop(file);
                return Ok(Some(ReclaimGuard { path: guard_path }));
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                match std::fs::symlink_metadata(&guard_path) {
                    Ok(meta) => {
                        if is_symlink_or_reparse(&meta) || !meta.file_type().is_file() {
                            return Err(CoreError::PathTraversalDenied(
                                "download lock reclaim guard must be a regular file".to_owned(),
                            ));
                        }
                        if retry == 0
                            && is_mtime_older_than(meta.modified().ok(), RECLAIM_GUARD_TTL)
                        {
                            let stale_guard =
                                unique_sibling_path(locks_dir, guard_name, "stale", nonce)?;
                            if std::fs::rename(&guard_path, &stale_guard).is_ok() {
                                let _ = remove_file_if_exists(&stale_guard);
                                continue;
                            }
                        }
                    }
                    Err(meta_err) if meta_err.kind() == ErrorKind::NotFound && retry == 0 => {
                        continue;
                    }
                    Err(_) => {}
                }
                return Ok(None);
            }
            Err(err) if is_transient_fs_contention(&err) => {
                if let Ok(meta) = std::fs::symlink_metadata(&guard_path)
                    && (is_symlink_or_reparse(&meta) || !meta.file_type().is_file())
                {
                    return Err(CoreError::PathTraversalDenied(
                        "download lock reclaim guard must be a regular file".to_owned(),
                    ));
                }
                return Ok(None);
            }
            Err(err) => {
                return Err(io_storage_error("create download lock reclaim guard", err));
            }
        }
    }
    Ok(None)
}

fn acquire_reclaim_guard_with_retry(
    locks_dir: &Path,
    lock_path: &Path,
    nonce: &AtomicU64,
) -> Result<Option<ReclaimGuard>, CoreError> {
    for attempt in 0..MAX_FS_CONTENTION_ATTEMPTS {
        if let Some(guard) = try_acquire_reclaim_guard(locks_dir, lock_path, nonce)? {
            return Ok(Some(guard));
        }
        if attempt + 1 < MAX_FS_CONTENTION_ATTEMPTS {
            std::thread::sleep(FS_CONTENTION_RETRY_DELAY);
        }
    }
    Ok(None)
}

fn rename_lock_to_stale_path(
    locks_dir: &Path,
    lock_path: &Path,
    nonce: &AtomicU64,
) -> Result<Option<StaleFileCleanup>, CoreError> {
    let lock_name = lock_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            CoreError::PathTraversalDenied("download lock filename invalid".to_owned())
        })?;
    let mut last_err: Option<std::io::Error> = None;
    for attempt in 0..MAX_FS_CONTENTION_ATTEMPTS {
        let stale_path = unique_sibling_path(locks_dir, lock_name, "stale", nonce)?;
        match std::fs::rename(lock_path, &stale_path) {
            Ok(()) => return Ok(Some(StaleFileCleanup { path: stale_path })),
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) if is_transient_fs_contention(&err) => {
                last_err = Some(err);
                if attempt + 1 < MAX_FS_CONTENTION_ATTEMPTS {
                    std::thread::sleep(FS_CONTENTION_RETRY_DELAY);
                }
            }
            Err(err) => {
                return Err(io_storage_error("move stale asset download lock file", err));
            }
        }
    }
    match last_err {
        Some(err) => Err(io_storage_error("move stale asset download lock file", err)),
        None => Ok(None),
    }
}

fn rename_lock_to_stale_and_remove(
    locks_dir: &Path,
    lock_path: &Path,
    nonce: &AtomicU64,
) -> Result<bool, CoreError> {
    let moved = rename_lock_to_stale_path(locks_dir, lock_path, nonce)?;
    let existed = moved.is_some();
    drop(moved);
    Ok(existed)
}

fn serialize_lock_record(record: &DownloadLockRecord) -> Result<Vec<u8>, CoreError> {
    let payload = serde_json::to_vec(record).map_err(|err| {
        CoreError::StorageFailure(format!("serialize asset download lock record: {err}"))
    })?;
    if payload.len() > MAX_LOCK_FILE_BYTES {
        return Err(CoreError::StorageFailure(format!(
            "serialized asset download lock record exceeds {MAX_LOCK_FILE_BYTES} bytes"
        )));
    }
    Ok(payload)
}

fn write_new_lock_file(path: &Path, payload: &[u8]) -> Result<bool, CoreError> {
    let mut last_err: Option<std::io::Error> = None;
    for attempt in 0..MAX_FS_CONTENTION_ATTEMPTS {
        let mut file = match OpenOptions::new().write(true).create_new(true).open(path) {
            Ok(file) => file,
            Err(err) if err.kind() == ErrorKind::AlreadyExists => return Ok(false),
            Err(err) if is_transient_fs_contention(&err) => {
                let _ = check_regular_lock_file_or_absent(path)?;
                last_err = Some(err);
                if attempt + 1 < MAX_FS_CONTENTION_ATTEMPTS {
                    std::thread::sleep(FS_CONTENTION_RETRY_DELAY);
                }
                continue;
            }
            Err(err) => return Err(io_storage_error("create asset download lock file", err)),
        };
        if let Err(err) = file.write_all(payload).and_then(|()| file.flush()) {
            drop(file);
            let _ = remove_file_if_exists(path);
            return Err(io_storage_error("write asset download lock file", err));
        }
        drop(file);
        return Ok(true);
    }
    match last_err {
        Some(err) => Err(io_storage_error("create asset download lock file", err)),
        None => Ok(false),
    }
}

fn build_lock_record(
    url_sha256: &str,
    now_ms: i64,
    lock_ttl: Duration,
    nonce: &AtomicU64,
) -> DownloadLockRecord {
    let pid = std::process::id();
    let seq = nonce.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let rand_bits = RandomState::new().hash_one((pid, seq, nanos));
    let token = format!("{pid}-{nanos}-{seq}-{rand_bits:016x}");
    let clamped_ttl = clamp_lock_ttl(lock_ttl);
    let ttl_ms = i64::try_from(clamped_ttl.as_millis()).unwrap_or(i64::MAX);
    DownloadLockRecord {
        pid,
        url_sha256: url_sha256.to_owned(),
        token,
        acquired_at_ms: now_ms,
        expires_at_ms: now_ms.saturating_add(ttl_ms),
    }
}

fn try_acquire_lock_once(
    locks_dir: &Path,
    lock_path: &Path,
    url_sha256: &str,
    lock_ttl: Duration,
    clock: &dyn Clock,
    nonce: &AtomicU64,
) -> Result<Option<DownloadLockGuard>, CoreError> {
    let _ = check_regular_lock_file_or_absent(lock_path)?;
    let now_ms = clock.now_epoch_ms();
    let record = build_lock_record(url_sha256, now_ms, lock_ttl, nonce);
    let payload = serialize_lock_record(&record)?;

    if write_new_lock_file(lock_path, &payload)? {
        return Ok(Some(DownloadLockGuard {
            lock_path: lock_path.to_path_buf(),
            locks_dir: locks_dir.to_path_buf(),
            record,
            nonce: AtomicU64::new(RandomState::new().hash_one(0u64)),
            released: false,
        }));
    }

    let corrupt_threshold = clamp_lock_ttl(lock_ttl).min(CORRUPT_LOCK_RECLAIM_CAP);
    match classify_lock_file(lock_path, now_ms, corrupt_threshold)? {
        LockFileState::Missing => {
            if write_new_lock_file(lock_path, &payload)? {
                return Ok(Some(DownloadLockGuard {
                    lock_path: lock_path.to_path_buf(),
                    locks_dir: locks_dir.to_path_buf(),
                    record,
                    nonce: AtomicU64::new(RandomState::new().hash_one(0u64)),
                    released: false,
                }));
            }
            Ok(None)
        }
        LockFileState::Active | LockFileState::FreshUnreadable => Ok(None),
        LockFileState::Reclaimable => {
            let Some(_reclaim_guard) = try_acquire_reclaim_guard(locks_dir, lock_path, nonce)?
            else {
                return Ok(None);
            };
            let recheck_now_ms = clock.now_epoch_ms();
            match classify_lock_file(lock_path, recheck_now_ms, corrupt_threshold)? {
                LockFileState::Active | LockFileState::FreshUnreadable => return Ok(None),
                LockFileState::Missing => {}
                LockFileState::Reclaimable => {
                    let stale_cleanup = rename_lock_to_stale_path(locks_dir, lock_path, nonce)?;
                    let fresh_record =
                        build_lock_record(url_sha256, recheck_now_ms, lock_ttl, nonce);
                    let fresh_payload = serialize_lock_record(&fresh_record)?;
                    let acquired = write_new_lock_file(lock_path, &fresh_payload)?;
                    drop(stale_cleanup);
                    if acquired {
                        return Ok(Some(DownloadLockGuard {
                            lock_path: lock_path.to_path_buf(),
                            locks_dir: locks_dir.to_path_buf(),
                            record: fresh_record,
                            nonce: AtomicU64::new(RandomState::new().hash_one(0u64)),
                            released: false,
                        }));
                    }
                    return Ok(None);
                }
            }
            let fresh_record = build_lock_record(url_sha256, recheck_now_ms, lock_ttl, nonce);
            let fresh_payload = serialize_lock_record(&fresh_record)?;
            if write_new_lock_file(lock_path, &fresh_payload)? {
                return Ok(Some(DownloadLockGuard {
                    lock_path: lock_path.to_path_buf(),
                    locks_dir: locks_dir.to_path_buf(),
                    record: fresh_record,
                    nonce: AtomicU64::new(RandomState::new().hash_one(0u64)),
                    released: false,
                }));
            }
            Ok(None)
        }
    }
}

fn inspect_cached_blob(
    canon_cache_root: &Path,
    canon_sha256_dir: &Path,
    expected_sha256: &str,
) -> Result<CachedBlobState, CoreError> {
    let valid_sha = validate_sha256_hex(expected_sha256)?;
    let Some(first2) = valid_sha.get(..2) else {
        return Err(CoreError::InvalidInput("invalid sha256 prefix".to_owned()));
    };
    let bucket_dir = canon_sha256_dir.join(first2);
    let canon_bucket = match std::fs::symlink_metadata(&bucket_dir) {
        Ok(_) => verify_contained_directory(
            &bucket_dir,
            canon_cache_root,
            3,
            "cache assets/sha256 prefix directory",
        )?,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(CachedBlobState::Missing),
        Err(err) => return Err(io_storage_error("stat cache prefix directory", err)),
    };
    let blob_path = canon_bucket.join(&valid_sha);
    let meta = match std::fs::symlink_metadata(&blob_path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(CachedBlobState::Missing),
        Err(err) => return Err(io_storage_error("stat cached asset blob", err)),
    };
    if is_symlink_or_reparse(&meta) {
        return Err(CoreError::PathTraversalDenied(
            "cached asset blob must not be a symlink or reparse point".to_owned(),
        ));
    }
    if !meta.file_type().is_file() {
        return Err(CoreError::PathTraversalDenied(
            "cached asset blob must be a regular file".to_owned(),
        ));
    }
    let canon_blob = std::fs::canonicalize(&blob_path).map_err(|err| {
        CoreError::PathTraversalDenied(format!("failed to canonicalize cached asset blob: {err}"))
    })?;
    if !canon_blob.starts_with(canon_cache_root)
        || canon_blob.parent() != Some(canon_bucket.as_path())
    {
        return Err(CoreError::PathTraversalDenied(
            "cached asset blob escaped shared cache root".to_owned(),
        ));
    }
    let (actual_sha, size_bytes) = stream_sha256_file(&canon_blob)?;
    if actual_sha == valid_sha {
        Ok(CachedBlobState::Valid(VerifiedBlob {
            sha256: actual_sha,
            size_bytes,
            canon_path: canon_blob,
            canon_cache_root: canon_cache_root.to_path_buf(),
        }))
    } else {
        Ok(CachedBlobState::Corrupt(canon_blob))
    }
}

fn quarantine_and_remove_corrupt_blob(
    corrupt_blob: &Path,
    canon_tmp_dir: &Path,
    sha256_label: &str,
    nonce: &AtomicU64,
) -> Result<(), CoreError> {
    let quarantine_path = unique_sibling_path(canon_tmp_dir, sha256_label, "corrupt", nonce)?;
    set_file_writable_best_effort(corrupt_blob);
    match std::fs::rename(corrupt_blob, &quarantine_path) {
        Ok(()) => {
            set_file_writable_best_effort(&quarantine_path);
            remove_file_if_exists(&quarantine_path)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(_) => remove_file_if_exists(corrupt_blob),
    }
}

fn persist_verified_part(
    part_path: &Path,
    layout: &CacheLayout,
    actual_sha256: &str,
    size_bytes: u64,
    nonce: &AtomicU64,
) -> Result<VerifiedBlob, CoreError> {
    let canon_bucket =
        ensure_sha256_bucket(&layout.canon_root, &layout.canon_sha256_dir, actual_sha256)?;
    let blob_path = canon_bucket.join(actual_sha256);

    match std::fs::symlink_metadata(&blob_path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) || !meta.file_type().is_file() {
                set_file_writable_best_effort(part_path);
                let _ = remove_file_if_exists(part_path);
                return Err(CoreError::PathTraversalDenied(
                    "target asset blob path must not be a symlink, reparse point, or directory"
                        .to_owned(),
                ));
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => return Err(io_storage_error("stat target asset blob path", err)),
    }

    set_file_readonly(part_path)?;

    match std::fs::rename(part_path, &blob_path) {
        Ok(()) => {}
        Err(rename_err) => {
            match inspect_cached_blob(&layout.canon_root, &layout.canon_sha256_dir, actual_sha256)?
            {
                CachedBlobState::Valid(existing) => {
                    set_file_writable_best_effort(part_path);
                    let _ = remove_file_if_exists(part_path);
                    let _ = set_file_readonly(&existing.canon_path);
                    return Ok(existing);
                }
                CachedBlobState::Corrupt(corrupt_path) => {
                    quarantine_and_remove_corrupt_blob(
                        &corrupt_path,
                        &layout.canon_tmp_dir,
                        actual_sha256,
                        nonce,
                    )?;
                    if let Err(retry_err) = std::fs::rename(part_path, &blob_path) {
                        set_file_writable_best_effort(part_path);
                        let _ = remove_file_if_exists(part_path);
                        return Err(io_storage_error(
                            "persist asset cache blob after corrupt quarantine",
                            retry_err,
                        ));
                    }
                }
                CachedBlobState::Missing => {
                    set_file_writable_best_effort(part_path);
                    return Err(io_storage_error("persist asset cache blob", rename_err));
                }
            }
        }
    }

    let canon_blob = std::fs::canonicalize(&blob_path).map_err(|err| {
        CoreError::PathTraversalDenied(format!(
            "failed to canonicalize persisted asset blob: {err}"
        ))
    })?;
    if !canon_blob.starts_with(&layout.canon_root)
        || canon_blob.parent() != Some(canon_bucket.as_path())
    {
        return Err(CoreError::PathTraversalDenied(
            "persisted asset blob escaped shared cache root".to_owned(),
        ));
    }
    Ok(VerifiedBlob {
        sha256: actual_sha256.to_owned(),
        size_bytes,
        canon_path: canon_blob,
        canon_cache_root: layout.canon_root.clone(),
    })
}

fn inspect_existing_destination(
    dest_path: &Path,
    canon_asset_dir: &Path,
    canon_blob: &Path,
    expected_sha256: &str,
    expected_size: u64,
) -> Result<bool, CoreError> {
    let meta = match std::fs::symlink_metadata(dest_path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(io_storage_error("inspect workspace asset destination", err)),
    };
    if is_symlink_or_reparse(&meta) {
        let canon_target = std::fs::canonicalize(dest_path).map_err(|err| {
            CoreError::PathTraversalDenied(format!(
                "existing asset mapping is a dangling symlink or unreadable reparse point: {err}"
            ))
        })?;
        if canon_target != canon_blob {
            return Err(CoreError::PathTraversalDenied(
                "existing asset symlink points outside verified cache blob".to_owned(),
            ));
        }
        let target_meta = std::fs::metadata(dest_path).map_err(|err| {
            CoreError::PathTraversalDenied(format!(
                "existing asset symlink target is inaccessible: {err}"
            ))
        })?;
        if !target_meta.is_file() {
            return Err(CoreError::PathTraversalDenied(
                "existing asset symlink target must be a regular file".to_owned(),
            ));
        }
        return Ok(true);
    }
    if !meta.file_type().is_file() {
        return Err(CoreError::PathTraversalDenied(
            "existing asset destination must be a regular file".to_owned(),
        ));
    }
    let canon_dest = std::fs::canonicalize(dest_path).map_err(|err| {
        CoreError::PathTraversalDenied(format!(
            "failed to canonicalize existing asset destination: {err}"
        ))
    })?;
    if !canon_dest.starts_with(canon_asset_dir) {
        return Err(CoreError::PathTraversalDenied(
            "existing asset destination escaped workspace assets directory".to_owned(),
        ));
    }
    let (actual_sha, actual_size) = stream_sha256_file(&canon_dest)?;
    if actual_sha != expected_sha256 || actual_size != expected_size {
        return Err(CoreError::StorageFailure(format!(
            "existing_asset_checksum_mismatch: destination has sha256={actual_sha} ({actual_size} bytes), expected sha256={expected_sha256} ({expected_size} bytes)"
        )));
    }
    Ok(true)
}

impl LinkStrategy for SystemLinkStrategy {
    fn create_symlink(&self, src_blob: &Path, dst_path: &Path) -> std::io::Result<()> {
        create_file_symlink(src_blob, dst_path)
    }

    fn create_hardlink(&self, src_blob: &Path, dst_path: &Path) -> std::io::Result<()> {
        std::fs::hard_link(src_blob, dst_path)
    }

    fn copy_bounded(
        &self,
        src_blob: &Path,
        dst_path: &Path,
        max_bytes: u64,
    ) -> Result<u64, CoreError> {
        let src_meta = std::fs::symlink_metadata(src_blob)
            .map_err(|err| io_storage_error("stat source asset blob for copy", err))?;
        if is_symlink_or_reparse(&src_meta) || !src_meta.file_type().is_file() {
            return Err(CoreError::PathTraversalDenied(
                "source asset blob for copy must be a regular non-symlink file".to_owned(),
            ));
        }
        if src_meta.len() > max_bytes {
            return Err(CoreError::ExecutionFailure(format!(
                "asset_copy_exceeds_limit: source size {} bytes exceeds limit {} bytes",
                src_meta.len(),
                max_bytes
            )));
        }
        let parent = dst_path.parent().ok_or_else(|| {
            CoreError::PathTraversalDenied("asset destination has no parent directory".to_owned())
        })?;
        let base_name = dst_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                CoreError::PathTraversalDenied("asset destination has invalid filename".to_owned())
            })?;
        let local_nonce = AtomicU64::new(RandomState::new().hash_one(0u64));
        let tmp_path = unique_sibling_path(parent, base_name, "copytmp", &local_nonce)?;

        let mut src =
            File::open(src_blob).map_err(|err| io_storage_error("open source asset blob", err))?;
        let mut dst = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|err| io_storage_error("create bounded asset copy temp file", err))?;

        let mut buf = [0u8; STREAM_IO_BUFFER_BYTES];
        let mut copied = 0u64;
        loop {
            match src.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    copied = copied.saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
                    if copied > max_bytes {
                        drop(dst);
                        let _ = remove_file_if_exists(&tmp_path);
                        return Err(CoreError::ExecutionFailure(format!(
                            "asset_copy_exceeds_limit: copied bytes {copied} exceed limit {max_bytes}"
                        )));
                    }
                    if let Err(err) = dst.write_all(&buf[..n]) {
                        drop(dst);
                        let _ = remove_file_if_exists(&tmp_path);
                        return Err(io_storage_error("write bounded asset copy", err));
                    }
                }
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) => {
                    drop(dst);
                    let _ = remove_file_if_exists(&tmp_path);
                    return Err(io_storage_error("read source asset blob for copy", err));
                }
            }
        }
        if let Err(err) = dst.flush() {
            drop(dst);
            let _ = remove_file_if_exists(&tmp_path);
            return Err(io_storage_error("flush bounded asset copy", err));
        }
        drop(dst);

        if let Err(err) = set_file_readonly(&tmp_path) {
            set_file_writable_best_effort(&tmp_path);
            let _ = remove_file_if_exists(&tmp_path);
            return Err(err);
        }

        match std::fs::symlink_metadata(dst_path) {
            Ok(_) => {
                set_file_writable_best_effort(&tmp_path);
                let _ = remove_file_if_exists(&tmp_path);
                return Err(CoreError::StorageFailure(
                    "asset destination appeared concurrently during copy".to_owned(),
                ));
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => {
                set_file_writable_best_effort(&tmp_path);
                let _ = remove_file_if_exists(&tmp_path);
                return Err(io_storage_error("re-stat destination before rename", err));
            }
        }

        if let Err(err) = std::fs::rename(&tmp_path, dst_path) {
            set_file_writable_best_effort(&tmp_path);
            let _ = remove_file_if_exists(&tmp_path);
            return Err(io_storage_error("commit bounded asset copy", err));
        }
        Ok(copied)
    }
}

struct FinalizeTarget<'a> {
    canon_ws_root: &'a Path,
    asset_id: &'a str,
    normalized_url: &'a str,
    filename: &'a str,
    cache_hit: bool,
}

impl AssetCacheManager {
    pub fn new(config: AssetCacheConfig) -> Self {
        let initial_nonce = RandomState::new().hash_one(0u64);
        Self {
            config,
            nonce: AtomicU64::new(initial_nonce),
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(AssetCacheConfig::default())
    }

    pub fn config(&self) -> &AssetCacheConfig {
        &self.config
    }

    pub fn acquire_download_lock(
        &self,
        cache_root: &Path,
        url_sha256: &str,
        clock: &dyn Clock,
    ) -> Result<DownloadLockGuard, CoreError> {
        let valid_url_hash = validate_sha256_hex(url_sha256)?;
        let resolved = ResolvedCacheRoot {
            path: cache_root.to_path_buf(),
            is_workspace_fallback: false,
        };
        let canon_root = ensure_cache_root_dir(cache_root, &resolved)?;
        let layout = ensure_cache_layout_in_root(&canon_root)?;
        let lock_path = layout
            .canon_locks_dir
            .join(format!("{valid_url_hash}.lock"));

        let wait_timeout = clamp_lock_wait_timeout(self.config.lock_wait_timeout);
        let poll_interval = clamp_lock_poll_interval(self.config.lock_poll_interval);
        let deadline = bounded_std_deadline(wait_timeout);

        loop {
            if let Some(guard) = try_acquire_lock_once(
                &layout.canon_locks_dir,
                &lock_path,
                &valid_url_hash,
                self.config.lock_ttl,
                clock,
                &self.nonce,
            )? {
                return Ok(guard);
            }
            let sleep_for = match deadline {
                Some(limit) => {
                    let now = Instant::now();
                    if now >= limit {
                        return Err(CoreError::ResourceBusy(format!(
                            "asset download lock is busy for {valid_url_hash}"
                        )));
                    }
                    limit.saturating_duration_since(now).min(poll_interval)
                }
                None => poll_interval,
            };
            std::thread::sleep(sleep_for);
        }
    }

    async fn acquire_download_lock_async(
        &self,
        canon_locks_dir: &Path,
        url_sha256: &str,
        clock: &dyn Clock,
    ) -> Result<DownloadLockGuard, CoreError> {
        let valid_url_hash = validate_sha256_hex(url_sha256)?;
        let lock_path = canon_locks_dir.join(format!("{valid_url_hash}.lock"));
        let wait_timeout = clamp_lock_wait_timeout(self.config.lock_wait_timeout);
        let poll_interval = clamp_lock_poll_interval(self.config.lock_poll_interval);
        let deadline = bounded_tokio_deadline(wait_timeout);

        loop {
            if let Some(guard) = try_acquire_lock_once(
                canon_locks_dir,
                &lock_path,
                &valid_url_hash,
                self.config.lock_ttl,
                clock,
                &self.nonce,
            )? {
                return Ok(guard);
            }
            let sleep_for = match deadline {
                Some(limit) => {
                    let now = tokio::time::Instant::now();
                    if now >= limit {
                        return Err(CoreError::ResourceBusy(format!(
                            "asset download lock is busy for {valid_url_hash}"
                        )));
                    }
                    limit.saturating_duration_since(now).min(poll_interval)
                }
                None => poll_interval,
            };
            tokio::time::sleep(sleep_for).await;
        }
    }

    pub fn map_blob_to_workspace(
        &self,
        workspace_root: &Path,
        asset_id: &str,
        filename: &str,
        blob: &VerifiedBlob,
        link_strategy: &dyn LinkStrategy,
    ) -> Result<AssetMapping, CoreError> {
        let valid_asset_id = validate_asset_id(asset_id)?;
        let valid_filename = validate_single_filename(filename)?;
        let valid_sha = validate_sha256_hex(&blob.sha256)?;

        let blob_meta = std::fs::symlink_metadata(&blob.canon_path)
            .map_err(|err| io_storage_error("stat verified cache blob", err))?;
        if is_symlink_or_reparse(&blob_meta) || !blob_meta.file_type().is_file() {
            return Err(CoreError::PathTraversalDenied(
                "verified cache blob must be a regular non-symlink file".to_owned(),
            ));
        }
        let canon_cache_root = std::fs::canonicalize(&blob.canon_cache_root)
            .map_err(|err| io_storage_error("canonicalize cache root", err))?;
        let canon_blob = std::fs::canonicalize(&blob.canon_path)
            .map_err(|err| io_storage_error("canonicalize verified cache blob", err))?;
        if !canon_blob.starts_with(&canon_cache_root) {
            return Err(CoreError::PathTraversalDenied(
                "verified cache blob escaped cache root".to_owned(),
            ));
        }

        let canon_ws_root = canonicalize_workspace_root(workspace_root)?;
        let canon_siftrun = ensure_contained_subdir(
            &canon_ws_root,
            ".siftrun",
            &canon_ws_root,
            1,
            ".siftrun directory",
        )?;
        let canon_assets = ensure_contained_subdir(
            &canon_siftrun,
            "assets",
            &canon_ws_root,
            2,
            ".siftrun/assets directory",
        )?;
        let canon_asset_dir = ensure_contained_subdir(
            &canon_assets,
            &valid_asset_id,
            &canon_ws_root,
            3,
            ".siftrun/assets/<asset_id> directory",
        )?;

        let dest_path = canon_asset_dir.join(&valid_filename);
        let workspace_rel = format!(".siftrun/assets/{valid_asset_id}/{valid_filename}");
        let cache_path_str = format_clean_path(&canon_blob);

        if inspect_existing_destination(
            &dest_path,
            &canon_asset_dir,
            &canon_blob,
            &valid_sha,
            blob.size_bytes,
        )? {
            return Ok(AssetMapping {
                asset_id: valid_asset_id,
                workspace_rel,
                cache_path: cache_path_str,
                mode: AssetMappingMode::AlreadyMapped,
                sha256: valid_sha,
                size_bytes: blob.size_bytes,
                copied_warning: None,
            });
        }

        match link_strategy.create_symlink(&canon_blob, &dest_path) {
            Ok(()) => {
                return Ok(AssetMapping {
                    asset_id: valid_asset_id,
                    workspace_rel,
                    cache_path: cache_path_str,
                    mode: AssetMappingMode::Symlink,
                    sha256: valid_sha,
                    size_bytes: blob.size_bytes,
                    copied_warning: None,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if inspect_existing_destination(
                    &dest_path,
                    &canon_asset_dir,
                    &canon_blob,
                    &valid_sha,
                    blob.size_bytes,
                )? {
                    return Ok(AssetMapping {
                        asset_id: valid_asset_id,
                        workspace_rel,
                        cache_path: cache_path_str,
                        mode: AssetMappingMode::AlreadyMapped,
                        sha256: valid_sha,
                        size_bytes: blob.size_bytes,
                        copied_warning: None,
                    });
                }
            }
            Err(_) => {}
        }

        match link_strategy.create_hardlink(&canon_blob, &dest_path) {
            Ok(()) => {
                return Ok(AssetMapping {
                    asset_id: valid_asset_id,
                    workspace_rel,
                    cache_path: cache_path_str,
                    mode: AssetMappingMode::Hardlink,
                    sha256: valid_sha,
                    size_bytes: blob.size_bytes,
                    copied_warning: None,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if inspect_existing_destination(
                    &dest_path,
                    &canon_asset_dir,
                    &canon_blob,
                    &valid_sha,
                    blob.size_bytes,
                )? {
                    return Ok(AssetMapping {
                        asset_id: valid_asset_id,
                        workspace_rel,
                        cache_path: cache_path_str,
                        mode: AssetMappingMode::AlreadyMapped,
                        sha256: valid_sha,
                        size_bytes: blob.size_bytes,
                        copied_warning: None,
                    });
                }
            }
            Err(_) => {}
        }

        let effective_max_copy = self.config.max_copy_bytes.min(MAX_ASSET_COPY_BYTES);
        if blob.size_bytes > effective_max_copy {
            return Err(CoreError::ExecutionFailure(format!(
                "asset_copy_exceeds_limit: asset '{valid_asset_id}' size {} bytes exceeds maximum copy limit {effective_max_copy} bytes",
                blob.size_bytes
            )));
        }

        match link_strategy.copy_bounded(&canon_blob, &dest_path, effective_max_copy) {
            Ok(copied_bytes) => Ok(AssetMapping {
                asset_id: valid_asset_id,
                workspace_rel,
                cache_path: cache_path_str,
                mode: AssetMappingMode::Copy,
                sha256: valid_sha,
                size_bytes: blob.size_bytes,
                copied_warning: Some(format!(
                    "asset mapped via read-only copy ({copied_bytes} bytes) because symlink and hardlink failed"
                )),
            }),
            Err(copy_err) => {
                if inspect_existing_destination(
                    &dest_path,
                    &canon_asset_dir,
                    &canon_blob,
                    &valid_sha,
                    blob.size_bytes,
                )? {
                    Ok(AssetMapping {
                        asset_id: valid_asset_id,
                        workspace_rel,
                        cache_path: cache_path_str,
                        mode: AssetMappingMode::AlreadyMapped,
                        sha256: valid_sha,
                        size_bytes: blob.size_bytes,
                        copied_warning: None,
                    })
                } else {
                    Err(copy_err)
                }
            }
        }
    }

    pub async fn prefetch_and_map(
        &self,
        workspace_root: &Path,
        request: &AssetPrefetchRequest,
        store: &dyn ExperimentStore,
        clock: &dyn Clock,
        downloader: &dyn AssetDownloader,
        link_strategy: &dyn LinkStrategy,
    ) -> Result<AssetPrefetchOutcome, CoreError> {
        let valid_asset_id = validate_asset_id(&request.asset_id)?;
        let normalized_url = validate_asset_url(&request.url)?;
        let expected_sha = request
            .expected_sha256
            .as_deref()
            .map(validate_sha256_hex)
            .transpose()?;
        let filename = match request.filename_override.as_deref() {
            Some(explicit) => validate_single_filename(explicit)?,
            None => derive_safe_filename(&normalized_url),
        };

        let canon_ws_root = canonicalize_workspace_root(workspace_root)?;
        let env = CacheEnvVars::from_process_env();
        let resolved = resolve_shared_cache_root_with_env(
            &canon_ws_root,
            self.config.cache_root_override.as_deref(),
            &env,
            cfg!(windows),
        )?;
        let layout = ensure_cache_layout(&canon_ws_root, &resolved)?;

        if let Some(ref expected) = expected_sha
            && let CachedBlobState::Valid(blob) =
                inspect_cached_blob(&layout.canon_root, &layout.canon_sha256_dir, expected)?
        {
            return self.finalize_and_map(
                FinalizeTarget {
                    canon_ws_root: &canon_ws_root,
                    asset_id: &valid_asset_id,
                    normalized_url: &normalized_url,
                    filename: &filename,
                    cache_hit: true,
                },
                blob,
                store,
                clock,
                link_strategy,
            );
        }

        let url_sha256 = sha256_hex(normalized_url.as_bytes());
        let lock_guard = self
            .acquire_download_lock_async(&layout.canon_locks_dir, &url_sha256, clock)
            .await?;

        if let Some(ref expected) = expected_sha {
            match inspect_cached_blob(&layout.canon_root, &layout.canon_sha256_dir, expected)? {
                CachedBlobState::Valid(blob) => {
                    drop(lock_guard);
                    return self.finalize_and_map(
                        FinalizeTarget {
                            canon_ws_root: &canon_ws_root,
                            asset_id: &valid_asset_id,
                            normalized_url: &normalized_url,
                            filename: &filename,
                            cache_hit: true,
                        },
                        blob,
                        store,
                        clock,
                        link_strategy,
                    );
                }
                CachedBlobState::Corrupt(corrupt_path) => {
                    quarantine_and_remove_corrupt_blob(
                        &corrupt_path,
                        &layout.canon_tmp_dir,
                        expected,
                        &self.nonce,
                    )?;
                }
                CachedBlobState::Missing => {}
            }
        }

        let part_path = layout.canon_tmp_dir.join(format!("{url_sha256}.part"));
        match std::fs::symlink_metadata(&part_path) {
            Ok(meta) => {
                if is_symlink_or_reparse(&meta) || !meta.file_type().is_file() {
                    return Err(CoreError::PathTraversalDenied(
                        "partial download file must not be a symlink, reparse point, or directory"
                            .to_owned(),
                    ));
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => return Err(io_storage_error("stat partial download file", err)),
        }

        let bearer_token = resolve_hf_token_for_url(&normalized_url, &self.config.hf_token_source)?;
        let dl_request = AssetDownloadRequest {
            url: normalized_url.clone(),
            part_path: part_path.clone(),
            timeout: clamp_download_timeout(self.config.download_timeout),
            bearer_token: bearer_token.clone(),
        };

        if let Err(err) = downloader.download(&dl_request).await {
            return Err(redact_core_error(err, bearer_token.as_deref()));
        }

        let part_meta = std::fs::symlink_metadata(&part_path).map_err(|err| {
            CoreError::ExecutionFailure(format!(
                "asset_download_missing_output: expected partial file after download: {err}"
            ))
        })?;
        if is_symlink_or_reparse(&part_meta) || !part_meta.file_type().is_file() {
            return Err(CoreError::PathTraversalDenied(
                "downloaded partial file must be a regular non-symlink file".to_owned(),
            ));
        }
        let canon_part = std::fs::canonicalize(&part_path).map_err(|err| {
            CoreError::PathTraversalDenied(format!(
                "failed to canonicalize downloaded partial file: {err}"
            ))
        })?;
        if !canon_part.starts_with(&layout.canon_tmp_dir) {
            return Err(CoreError::PathTraversalDenied(
                "downloaded partial file escaped cache tmp directory".to_owned(),
            ));
        }

        let (actual_sha256, size_bytes) = stream_sha256_file(&canon_part)?;
        if let Some(ref expected) = expected_sha
            && actual_sha256 != *expected
        {
            set_file_writable_best_effort(&canon_part);
            let _ = remove_file_if_exists(&canon_part);
            return Err(CoreError::ExecutionFailure(format!(
                "checksum_mismatch: expected {expected}, got {actual_sha256}"
            )));
        }

        let blob = persist_verified_part(
            &canon_part,
            &layout,
            &actual_sha256,
            size_bytes,
            &self.nonce,
        )?;
        drop(lock_guard);

        self.finalize_and_map(
            FinalizeTarget {
                canon_ws_root: &canon_ws_root,
                asset_id: &valid_asset_id,
                normalized_url: &normalized_url,
                filename: &filename,
                cache_hit: false,
            },
            blob,
            store,
            clock,
            link_strategy,
        )
    }

    fn finalize_and_map(
        &self,
        target: FinalizeTarget<'_>,
        blob: VerifiedBlob,
        store: &dyn ExperimentStore,
        clock: &dyn Clock,
        link_strategy: &dyn LinkStrategy,
    ) -> Result<AssetPrefetchOutcome, CoreError> {
        let now_ms = clock.now_epoch_ms();
        let created_at_ms = store
            .get_asset_cache(target.asset_id)
            .ok()
            .flatten()
            .map_or(now_ms, |existing| existing.created_at_ms);
        let record = AssetCacheRecord {
            asset_id: target.asset_id.to_owned(),
            source_url: target.normalized_url.to_owned(),
            sha256: blob.sha256.clone(),
            size_bytes: blob.size_bytes,
            cache_path: format_clean_path(&blob.canon_path),
            created_at_ms,
            last_used_at_ms: now_ms,
        };
        store.upsert_asset_cache(&record)?;
        let mapping = self.map_blob_to_workspace(
            target.canon_ws_root,
            target.asset_id,
            target.filename,
            &blob,
            link_strategy,
        )?;
        Ok(AssetPrefetchOutcome {
            record,
            mapping,
            cache_hit: target.cache_hit,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::ffi::OsString;
    use std::future::Future;
    use std::io::ErrorKind;
    use std::path::{Path, PathBuf};
    use std::pin::Pin;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use siftrun_core::{
        AssetMappingMode, CoreError, ErrorCode, ExperimentStore, MAX_ASSET_COPY_BYTES,
        MAX_TIMEOUT_SECS, sha256_hex, validate_asset_url,
    };

    use super::{
        AssetCacheConfig, AssetCacheManager, AssetDownloadRequest, AssetDownloader,
        AssetPrefetchRequest, CacheEnvVars, DEFAULT_ASSET_FILENAME, DownloadLockRecord,
        HfTokenSource, LinkStrategy, SystemCurlDownloader, SystemLinkStrategy, VerifiedBlob,
        bounded_std_deadline, bounded_tokio_deadline, build_curl_invocation, build_wget_invocation,
        clamp_download_timeout, clamp_lock_poll_interval, clamp_lock_ttl, clamp_lock_wait_timeout,
        derive_safe_filename, format_clean_path, format_curl_auth_config, is_symlink_or_reparse,
        redact_core_error, redact_secrets, resolve_hf_token_for_url,
        resolve_shared_cache_root_with_env, set_file_writable_best_effort, should_attach_hf_token,
        stream_sha256_file, validate_asset_id, validate_hf_token, validate_sha256_hex,
    };
    use crate::test_doubles::{FakeClock, InMemoryStore, find_python_binary};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDirGuard {
        path: PathBuf,
    }

    fn make_tree_writable_best_effort(root: &Path) {
        let Ok(entries) = std::fs::read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if is_symlink_or_reparse(&meta) {
                continue;
            }
            if meta.file_type().is_dir() {
                make_tree_writable_best_effort(&path);
            } else {
                set_file_writable_best_effort(&path);
            }
        }
    }

    impl TempDirGuard {
        fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "siftrun_asset_cache_{tag}_{}_{seq}_{nanos}",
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
            make_tree_writable_best_effort(&self.path);
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    struct RecordingDownloader {
        payload: Vec<u8>,
        calls: AtomicU64,
        recorded: Mutex<Vec<AssetDownloadRequest>>,
        fail_with: Option<CoreError>,
    }

    impl RecordingDownloader {
        fn new(payload: Vec<u8>) -> Self {
            Self {
                payload,
                calls: AtomicU64::new(0),
                recorded: Mutex::new(Vec::new()),
                fail_with: None,
            }
        }

        fn failing(message: impl Into<String>) -> Self {
            Self::failing_error(CoreError::ExecutionFailure(message.into()))
        }

        fn failing_error(err: CoreError) -> Self {
            Self {
                payload: Vec::new(),
                calls: AtomicU64::new(0),
                recorded: Mutex::new(Vec::new()),
                fail_with: Some(err),
            }
        }

        fn call_count(&self) -> u64 {
            self.calls.load(Ordering::Relaxed)
        }

        fn recorded_requests(&self) -> Vec<AssetDownloadRequest> {
            match self.recorded.lock() {
                Ok(guard) => guard.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            }
        }
    }

    impl AssetDownloader for RecordingDownloader {
        fn download<'a>(
            &'a self,
            request: &'a AssetDownloadRequest,
        ) -> Pin<Box<dyn Future<Output = Result<(), CoreError>> + Send + 'a>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            match self.recorded.lock() {
                Ok(mut guard) => guard.push(request.clone()),
                Err(poisoned) => poisoned.into_inner().push(request.clone()),
            }
            let payload = self.payload.clone();
            let fail_with = self.fail_with.clone();
            let part_path = request.part_path.clone();
            Box::pin(async move {
                if let Some(err) = fail_with {
                    return Err(err);
                }
                std::fs::write(&part_path, &payload).map_err(|err| {
                    CoreError::ExecutionFailure(format!("mock downloader write failed: {err}"))
                })?;
                Ok(())
            })
        }
    }

    struct MockLinkStrategy {
        allow_symlink: bool,
        allow_hardlink: bool,
        symlink_calls: AtomicU64,
        hardlink_calls: AtomicU64,
        copy_calls: AtomicU64,
    }

    impl MockLinkStrategy {
        fn new(allow_symlink: bool, allow_hardlink: bool) -> Self {
            Self {
                allow_symlink,
                allow_hardlink,
                symlink_calls: AtomicU64::new(0),
                hardlink_calls: AtomicU64::new(0),
                copy_calls: AtomicU64::new(0),
            }
        }
    }

    impl LinkStrategy for MockLinkStrategy {
        fn create_symlink(&self, src_blob: &Path, dst_path: &Path) -> std::io::Result<()> {
            self.symlink_calls.fetch_add(1, Ordering::Relaxed);
            if !self.allow_symlink {
                return Err(std::io::Error::new(
                    ErrorKind::PermissionDenied,
                    "simulated symlink denied",
                ));
            }
            if dst_path.exists() {
                return Err(std::io::Error::new(
                    ErrorKind::AlreadyExists,
                    "already exists",
                ));
            }
            std::fs::hard_link(src_blob, dst_path)
        }

        fn create_hardlink(&self, src_blob: &Path, dst_path: &Path) -> std::io::Result<()> {
            self.hardlink_calls.fetch_add(1, Ordering::Relaxed);
            if !self.allow_hardlink {
                return Err(std::io::Error::other("simulated EXDEV cross-device link"));
            }
            std::fs::hard_link(src_blob, dst_path)
        }

        fn copy_bounded(
            &self,
            src_blob: &Path,
            dst_path: &Path,
            max_bytes: u64,
        ) -> Result<u64, CoreError> {
            self.copy_calls.fetch_add(1, Ordering::Relaxed);
            SystemLinkStrategy.copy_bounded(src_blob, dst_path, max_bytes)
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
    fn shared_cache_root_resolution_follows_deterministic_precedence() -> Result<(), Box<dyn Error>>
    {
        let ws = Path::new("/work/repo");
        let explicit = Path::new("/custom/override");
        let full_env = CacheEnvVars {
            siftrun_cache_dir: Some(PathBuf::from("/env/siftrun")),
            xdg_cache_home: Some(PathBuf::from("/env/xdg")),
            home: Some(PathBuf::from("/env/home")),
            local_app_data: Some(PathBuf::from("C:/Users/tester/AppData/Local")),
        };

        let r1 = resolve_shared_cache_root_with_env(ws, Some(explicit), &full_env, false)?;
        assert_eq!(r1.path, PathBuf::from("/custom/override"));
        assert!(!r1.is_workspace_fallback);

        let r2 = resolve_shared_cache_root_with_env(ws, None, &full_env, false)?;
        assert_eq!(r2.path, PathBuf::from("/env/siftrun"));
        assert!(!r2.is_workspace_fallback);

        let unix_xdg_env = CacheEnvVars {
            siftrun_cache_dir: None,
            xdg_cache_home: Some(PathBuf::from("/env/xdg")),
            home: Some(PathBuf::from("/env/home")),
            local_app_data: Some(PathBuf::from("C:/Local")),
        };
        let r3 = resolve_shared_cache_root_with_env(ws, None, &unix_xdg_env, false)?;
        assert_eq!(r3.path, PathBuf::from("/env/xdg").join("siftrun"));

        let unix_home_env = CacheEnvVars {
            siftrun_cache_dir: None,
            xdg_cache_home: None,
            home: Some(PathBuf::from("/env/home")),
            local_app_data: None,
        };
        let r4 = resolve_shared_cache_root_with_env(ws, None, &unix_home_env, false)?;
        assert_eq!(
            r4.path,
            PathBuf::from("/env/home").join(".cache").join("siftrun")
        );

        let win_env = CacheEnvVars {
            siftrun_cache_dir: None,
            xdg_cache_home: Some(PathBuf::from("/ignored/on/windows")),
            home: Some(PathBuf::from("/ignored/on/windows")),
            local_app_data: Some(PathBuf::from("C:/LocalAppData")),
        };
        let r5 = resolve_shared_cache_root_with_env(ws, None, &win_env, true)?;
        assert_eq!(
            r5.path,
            PathBuf::from("C:/LocalAppData")
                .join("siftrun")
                .join("cache")
        );

        let empty_env = CacheEnvVars::default();
        let r6 = resolve_shared_cache_root_with_env(ws, None, &empty_env, false)?;
        assert_eq!(r6.path, ws.join(".siftrun").join("cache"));
        assert!(r6.is_workspace_fallback);

        let empty_override =
            resolve_shared_cache_root_with_env(ws, Some(Path::new("")), &empty_env, false);
        assert_eq!(
            empty_override.err().map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );
        Ok(())
    }

    #[test]
    fn url_expansion_sha_validation_filename_and_strict_hf_token_gating()
    -> Result<(), Box<dyn Error>> {
        let expanded = validate_asset_url("hf://openai-community/gpt2/model.safetensors")?;
        assert_eq!(
            expanded,
            "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors"
        );
        assert!(should_attach_hf_token(&expanded));
        assert!(should_attach_hf_token(
            "https://HUGGINGFACE.CO/org/repo/resolve/main/weights.bin"
        ));
        assert!(should_attach_hf_token(
            "https://huggingface.co:443/org/repo/resolve/main/weights.bin"
        ));

        for untrusted in [
            "http://huggingface.co/org/repo/resolve/main/weights.bin",
            "https://evil-huggingface.co/org/repo/weights.bin",
            "https://huggingface.co.evil.com/org/repo/weights.bin",
            "https://sub.huggingface.co/org/repo/weights.bin",
            "https://huggingface.co:8443/org/repo/weights.bin",
            "https://huggingface.co@evil.com/weights.bin",
            "https://user@huggingface.co/weights.bin",
            "https://huggingface.co./weights.bin",
            "https://example.com/huggingface.co/weights.bin",
        ] {
            assert!(
                !should_attach_hf_token(untrusted),
                "HF_TOKEN must NOT be attached to {untrusted}"
            );
        }

        let secret = "hf_super_secret_token_987654321";
        let trusted_curl = build_curl_invocation(
            &expanded,
            Path::new("part.bin"),
            Duration::from_secs(1800),
            Some(secret),
        )?;
        assert!(
            trusted_curl
                .args
                .iter()
                .all(|arg| !arg.to_string_lossy().contains(secret))
        );
        assert!(
            trusted_curl
                .stdin_payload
                .as_deref()
                .is_some_and(|cfg| cfg.contains(secret) && cfg.contains("Authorization: Bearer "))
        );

        let untrusted_curl = build_curl_invocation(
            "http://huggingface.co/org/repo/file.bin",
            Path::new("part.bin"),
            Duration::from_secs(1800),
            Some(secret),
        )?;
        assert!(untrusted_curl.stdin_payload.is_none());
        assert!(
            untrusted_curl
                .args
                .iter()
                .all(|arg| !arg.to_string_lossy().contains(secret))
        );

        let evil_wget = build_wget_invocation(
            "https://evil-huggingface.co/org/repo/file.bin",
            Path::new("part.bin"),
            Duration::from_secs(1800),
            Some(secret),
        )?;
        assert!(
            evil_wget
                .args
                .iter()
                .all(|arg| !arg.to_string_lossy().contains(secret))
        );

        let upper_sha = "A".repeat(64);
        assert_eq!(validate_sha256_hex(&upper_sha)?, "a".repeat(64));
        for bad_sha in ["", "abc", &"z".repeat(64), &"a".repeat(63), &"a".repeat(65)] {
            assert_eq!(
                validate_sha256_hex(bad_sha).err().map(|e| e.code()),
                Some(ErrorCode::InvalidInput)
            );
        }

        assert_eq!(
            derive_safe_filename("https://example.com/models/weights_v1.safetensors?download=1#a"),
            "weights_v1.safetensors"
        );
        assert_eq!(
            derive_safe_filename("https://example.com/models/"),
            DEFAULT_ASSET_FILENAME
        );
        assert_eq!(
            derive_safe_filename("https://example.com/models/."),
            DEFAULT_ASSET_FILENAME
        );
        assert_eq!(
            derive_safe_filename("https://example.com/models/.."),
            DEFAULT_ASSET_FILENAME
        );
        assert_eq!(
            derive_safe_filename("https://example.com/models/CON.bin"),
            DEFAULT_ASSET_FILENAME
        );
        assert_eq!(
            derive_safe_filename("https://example.com/models/.hidden"),
            DEFAULT_ASSET_FILENAME
        );

        assert_eq!(validate_asset_id("bert_base-v1.0")?, "bert_base-v1.0");
        for bad_id in ["", ".hidden", "trail.", "bad space", "CON"] {
            assert_eq!(
                validate_asset_id(bad_id).err().map(|e| e.code()),
                Some(ErrorCode::InvalidInput)
            );
        }
        for traversal_id in [".", "..", "../escape", "a/b", r"a\b", "a..b"] {
            assert_eq!(
                validate_asset_id(traversal_id).err().map(|e| e.code()),
                Some(ErrorCode::PathTraversalDenied)
            );
        }

        let leaked = format!("curl error Authorization: Bearer {secret} and raw {secret}");
        let redacted = redact_secrets(&leaked, Some(secret));
        assert!(!redacted.contains(secret));
        assert!(redacted.contains("[REDACTED]"));

        let req = AssetDownloadRequest {
            url: expanded,
            part_path: PathBuf::from("part.bin"),
            timeout: Duration::from_secs(10),
            bearer_token: Some(secret.to_owned()),
        };
        let debug_str = format!("{req:?}");
        assert!(!debug_str.contains(secret));
        assert!(debug_str.contains("[REDACTED]"));
        Ok(())
    }

    #[test]
    fn prefetch_gates_hf_token_end_to_end_and_redacts_errors() -> Result<(), Box<dyn Error>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws = TempDirGuard::new("hf_token_ws")?;
        let cache = TempDirGuard::new("hf_token_cache")?;
        let store = InMemoryStore::new();
        let clock = FakeClock::new(1_700_000_000_000);
        let secret = "hf_test_secret_value_abcdef";

        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            hf_token_source: HfTokenSource::Explicit(Some(secret.to_owned())),
            ..AssetCacheConfig::default()
        });
        let strategy = MockLinkStrategy::new(true, true);

        let payload = b"hf-model-weights".to_vec();
        let trusted_dl = RecordingDownloader::new(payload.clone());
        let outcome = rt.block_on(manager.prefetch_and_map(
            ws.path(),
            &AssetPrefetchRequest {
                asset_id: "hf_model".to_owned(),
                url: "hf://org/repo/model.bin".to_owned(),
                expected_sha256: Some(sha256_hex(&payload)),
                filename_override: None,
            },
            &store,
            &clock,
            &trusted_dl,
            &strategy,
        ))?;
        assert!(!outcome.cache_hit);
        assert_eq!(trusted_dl.call_count(), 1);
        let recorded = trusted_dl.recorded_requests();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].bearer_token.as_deref(), Some(secret));

        for (idx, untrusted_url) in [
            "http://huggingface.co/org/repo/resolve/main/file.bin",
            "https://evil-huggingface.co/org/repo/file.bin",
            "https://huggingface.co.evil.com/org/repo/file.bin",
        ]
        .iter()
        .enumerate()
        {
            let dl = RecordingDownloader::new(format!("payload-{idx}").into_bytes());
            let _ = rt.block_on(manager.prefetch_and_map(
                ws.path(),
                &AssetPrefetchRequest {
                    asset_id: format!("untrusted_{idx}"),
                    url: (*untrusted_url).to_owned(),
                    expected_sha256: None,
                    filename_override: None,
                },
                &store,
                &clock,
                &dl,
                &strategy,
            ))?;
            let reqs = dl.recorded_requests();
            assert_eq!(reqs.len(), 1);
            assert!(
                reqs[0].bearer_token.is_none(),
                "token leaked to untrusted url {untrusted_url}"
            );
        }

        let failing_dl = RecordingDownloader::failing(format!(
            "upstream failed with Authorization: Bearer {secret} ({secret})"
        ));
        let err = rt
            .block_on(manager.prefetch_and_map(
                ws.path(),
                &AssetPrefetchRequest {
                    asset_id: "failing_hf".to_owned(),
                    url: "https://huggingface.co/org/repo/resolve/main/fail.bin".to_owned(),
                    expected_sha256: None,
                    filename_override: None,
                },
                &store,
                &clock,
                &failing_dl,
                &strategy,
            ))
            .err()
            .ok_or("expected download error")?;
        let err_text = err.to_string();
        assert!(!err_text.contains(secret));
        assert!(err_text.contains("[REDACTED]"));
        Ok(())
    }

    #[test]
    fn cache_hit_bypasses_downloader_and_corrupt_blob_is_quarantined_and_redownloaded()
    -> Result<(), Box<dyn Error>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws = TempDirGuard::new("cache_hit_ws")?;
        let cache = TempDirGuard::new("cache_hit_root")?;
        let store = InMemoryStore::new();
        let clock = FakeClock::new(10_000);
        let strategy = MockLinkStrategy::new(true, true);

        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            hf_token_source: HfTokenSource::Explicit(None),
            ..AssetCacheConfig::default()
        });

        let payload = b"deterministic-checkpoint-bytes-v1".to_vec();
        let expected_sha = sha256_hex(&payload);
        let first2 = &expected_sha[..2];
        let bucket = cache.path().join("assets").join("sha256").join(first2);
        std::fs::create_dir_all(&bucket)?;
        let blob_path = bucket.join(&expected_sha);
        std::fs::write(&blob_path, &payload)?;

        let never_called_dl = RecordingDownloader::failing("downloader must not be invoked on hit");
        let hit = rt.block_on(manager.prefetch_and_map(
            ws.path(),
            &AssetPrefetchRequest {
                asset_id: "ckpt_v1".to_owned(),
                url: "https://example.com/checkpoints/model.pt".to_owned(),
                expected_sha256: Some(expected_sha.clone()),
                filename_override: None,
            },
            &store,
            &clock,
            &never_called_dl,
            &strategy,
        ))?;
        assert!(hit.cache_hit);
        assert_eq!(never_called_dl.call_count(), 0);
        assert_eq!(
            hit.mapping.workspace_rel,
            ".siftrun/assets/ckpt_v1/model.pt"
        );
        assert_eq!(hit.mapping.sha256, expected_sha);
        let persisted = store
            .get_asset_cache("ckpt_v1")?
            .ok_or("expected AssetCacheRecord to be upserted on cache hit")?;
        assert_eq!(persisted.sha256, expected_sha);
        assert_eq!(persisted.size_bytes, payload.len() as u64);
        assert_eq!(persisted.last_used_at_ms, 10_000);

        set_file_writable_best_effort(&blob_path);
        std::fs::write(&blob_path, b"corrupted-bytes")?;

        clock.advance(5_000);
        let ws2 = TempDirGuard::new("cache_corrupt_ws")?;
        let repair_dl = RecordingDownloader::new(payload.clone());
        let repaired = rt.block_on(manager.prefetch_and_map(
            ws2.path(),
            &AssetPrefetchRequest {
                asset_id: "ckpt_v1".to_owned(),
                url: "https://example.com/checkpoints/model.pt".to_owned(),
                expected_sha256: Some(expected_sha.clone()),
                filename_override: None,
            },
            &store,
            &clock,
            &repair_dl,
            &strategy,
        ))?;
        assert!(!repaired.cache_hit);
        assert_eq!(repair_dl.call_count(), 1);
        let (repaired_sha, repaired_size) = stream_sha256_file(&blob_path)?;
        assert_eq!(repaired_sha, expected_sha);
        assert_eq!(repaired_size, payload.len() as u64);
        let updated = store
            .get_asset_cache("ckpt_v1")?
            .ok_or("expected updated AssetCacheRecord")?;
        assert_eq!(updated.created_at_ms, 10_000);
        assert_eq!(updated.last_used_at_ms, 15_000);
        Ok(())
    }

    #[test]
    fn streaming_sha256_mismatch_deletes_part_file_immediately() -> Result<(), Box<dyn Error>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws = TempDirGuard::new("mismatch_ws")?;
        let cache = TempDirGuard::new("mismatch_cache")?;
        let store = InMemoryStore::new();
        let clock = FakeClock::new(20_000);
        let strategy = MockLinkStrategy::new(true, true);

        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            hf_token_source: HfTokenSource::Explicit(None),
            ..AssetCacheConfig::default()
        });

        let url = "https://example.com/datasets/train.parquet";
        let url_hash = sha256_hex(url.as_bytes());
        let expected = sha256_hex(b"expected-good-content");
        let bad_payload = vec![b'x'; 150_000];
        let dl = RecordingDownloader::new(bad_payload);

        let err = rt
            .block_on(manager.prefetch_and_map(
                ws.path(),
                &AssetPrefetchRequest {
                    asset_id: "dataset_bad".to_owned(),
                    url: url.to_owned(),
                    expected_sha256: Some(expected),
                    filename_override: None,
                },
                &store,
                &clock,
                &dl,
                &strategy,
            ))
            .err()
            .ok_or("expected checksum mismatch error")?;
        assert_eq!(err.code(), ErrorCode::ExecutionFailure);
        assert!(err.to_string().contains("checksum_mismatch:"));

        let part_path = cache.path().join("tmp").join(format!("{url_hash}.part"));
        assert!(!part_path.exists());
        assert_eq!(store.get_asset_cache("dataset_bad")?, None);
        Ok(())
    }

    #[test]
    fn atomic_lock_contention_raii_ownership_and_stale_rename_reclamation()
    -> Result<(), Box<dyn Error>> {
        let cache = TempDirGuard::new("lock_cache")?;
        let clock = FakeClock::new(100_000);
        let url_hash = sha256_hex(b"https://example.com/shared/blob.bin");

        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            lock_ttl: Duration::from_secs(10),
            lock_wait_timeout: Duration::from_millis(60),
            lock_poll_interval: Duration::from_millis(10),
            ..AssetCacheConfig::default()
        });

        let guard1 = manager.acquire_download_lock(cache.path(), &url_hash, &clock)?;
        assert!(guard1.lock_path().exists());
        let parsed: DownloadLockRecord =
            serde_json::from_slice(&std::fs::read(guard1.lock_path())?)?;
        assert_eq!(parsed.url_sha256, url_hash);
        assert_eq!(parsed.pid, std::process::id());
        assert_eq!(parsed.acquired_at_ms, 100_000);
        assert_eq!(parsed.expires_at_ms, 110_000);
        assert!(!parsed.token.is_empty());

        let busy_err = manager
            .acquire_download_lock(cache.path(), &url_hash, &clock)
            .err()
            .ok_or("expected ResourceBusy while active lock is held")?;
        assert_eq!(busy_err.code(), ErrorCode::ResourceBusy);

        clock.advance(15_000);
        let guard2 = manager.acquire_download_lock(cache.path(), &url_hash, &clock)?;
        assert_ne!(guard2.record().token, guard1.record().token);
        assert_eq!(guard2.record().acquired_at_ms, 115_000);

        drop(guard1);
        assert!(
            guard2.lock_path().exists(),
            "dropping expired guard1 must NOT remove guard2's re-acquired lock"
        );
        let still_guard2: DownloadLockRecord =
            serde_json::from_slice(&std::fs::read(guard2.lock_path())?)?;
        assert_eq!(still_guard2.token, guard2.record().token);

        let lock_path = guard2.lock_path().to_path_buf();
        drop(guard2);
        assert!(!lock_path.exists());

        let locks_dir = cache.path().join("locks");
        let leftovers: Vec<String> = std::fs::read_dir(&locks_dir)?
            .filter_map(|e| {
                e.ok()
                    .map(|item| item.file_name().to_string_lossy().into_owned())
            })
            .collect();
        assert!(
            leftovers.is_empty(),
            "expected zero leftover lock/stale files, found {leftovers:?}"
        );
        Ok(())
    }

    #[test]
    fn link_strategy_fallback_chain_copy_limit_and_existing_destination_checks()
    -> Result<(), Box<dyn Error>> {
        let ws = TempDirGuard::new("link_ws")?;
        let cache = TempDirGuard::new("link_cache")?;
        let payload = b"model-tensor-payload-bytes".to_vec();
        let sha = sha256_hex(&payload);
        let blob_dir = cache.path().join("assets").join("sha256").join(&sha[..2]);
        std::fs::create_dir_all(&blob_dir)?;
        let blob_path = blob_dir.join(&sha);
        std::fs::write(&blob_path, &payload)?;
        let verified = VerifiedBlob {
            sha256: sha.clone(),
            size_bytes: payload.len() as u64,
            canon_path: blob_path.canonicalize()?,
            canon_cache_root: cache.path().canonicalize()?,
        };

        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            ..AssetCacheConfig::default()
        });

        let sym_strategy = MockLinkStrategy::new(true, true);
        let m_sym = manager.map_blob_to_workspace(
            ws.path(),
            "asset_sym",
            "weights.bin",
            &verified,
            &sym_strategy,
        )?;
        assert_eq!(m_sym.mode, AssetMappingMode::Symlink);
        assert!(m_sym.copied_warning.is_none());
        assert_eq!(m_sym.workspace_rel, ".siftrun/assets/asset_sym/weights.bin");
        assert_eq!(m_sym.cache_path, format_clean_path(&verified.canon_path));

        let m_already = manager.map_blob_to_workspace(
            ws.path(),
            "asset_sym",
            "weights.bin",
            &verified,
            &sym_strategy,
        )?;
        assert_eq!(m_already.mode, AssetMappingMode::AlreadyMapped);
        assert!(m_already.copied_warning.is_none());

        let hl_strategy = MockLinkStrategy::new(false, true);
        let m_hl = manager.map_blob_to_workspace(
            ws.path(),
            "asset_hl",
            "weights.bin",
            &verified,
            &hl_strategy,
        )?;
        assert_eq!(m_hl.mode, AssetMappingMode::Hardlink);
        assert!(m_hl.copied_warning.is_none());
        assert_eq!(hl_strategy.symlink_calls.load(Ordering::Relaxed), 1);
        assert_eq!(hl_strategy.hardlink_calls.load(Ordering::Relaxed), 1);

        let copy_strategy = MockLinkStrategy::new(false, false);
        let m_copy = manager.map_blob_to_workspace(
            ws.path(),
            "asset_copy",
            "weights.bin",
            &verified,
            &copy_strategy,
        )?;
        assert_eq!(m_copy.mode, AssetMappingMode::Copy);
        assert!(m_copy.copied_warning.is_some());
        assert_eq!(copy_strategy.copy_calls.load(Ordering::Relaxed), 1);
        let copied_file = ws
            .path()
            .join(".siftrun")
            .join("assets")
            .join("asset_copy")
            .join("weights.bin");
        assert_eq!(std::fs::read(&copied_file)?, payload);

        let oversized_blob = VerifiedBlob {
            sha256: sha.clone(),
            size_bytes: MAX_ASSET_COPY_BYTES + 1,
            canon_path: verified.canon_path.clone(),
            canon_cache_root: verified.canon_cache_root.clone(),
        };
        let limit_err = manager
            .map_blob_to_workspace(
                ws.path(),
                "asset_huge",
                "huge.bin",
                &oversized_blob,
                &copy_strategy,
            )
            .err()
            .ok_or("expected copy limit rejection")?;
        assert_eq!(limit_err.code(), ErrorCode::ExecutionFailure);
        assert!(limit_err.to_string().contains("asset_copy_exceeds_limit:"));

        let dir_dest = ws
            .path()
            .join(".siftrun")
            .join("assets")
            .join("asset_dir_collision")
            .join("weights.bin");
        std::fs::create_dir_all(&dir_dest)?;
        let dir_err = manager
            .map_blob_to_workspace(
                ws.path(),
                "asset_dir_collision",
                "weights.bin",
                &verified,
                &sym_strategy,
            )
            .err()
            .ok_or("expected directory destination rejection")?;
        assert_eq!(dir_err.code(), ErrorCode::PathTraversalDenied);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn unix_symlink_escape_and_hostile_destination_are_rejected() -> Result<(), Box<dyn Error>> {
        let ws = TempDirGuard::new("unix_escape_ws")?;
        let outside = TempDirGuard::new("unix_escape_outside")?;
        let cache = TempDirGuard::new("unix_escape_cache")?;
        let payload = b"safe-blob".to_vec();
        let sha = sha256_hex(&payload);
        let blob_dir = cache.path().join("assets").join("sha256").join(&sha[..2]);
        std::fs::create_dir_all(&blob_dir)?;
        let blob_path = blob_dir.join(&sha);
        std::fs::write(&blob_path, &payload)?;
        let verified = VerifiedBlob {
            sha256: sha,
            size_bytes: payload.len() as u64,
            canon_path: blob_path.canonicalize()?,
            canon_cache_root: cache.path().canonicalize()?,
        };
        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            ..AssetCacheConfig::default()
        });

        let siftrun_dir = ws.path().join(".siftrun");
        std::fs::create_dir_all(&siftrun_dir)?;
        std::os::unix::fs::symlink(outside.path(), siftrun_dir.join("assets"))?;
        let escape_err = manager
            .map_blob_to_workspace(
                ws.path(),
                "escape_id",
                "weights.bin",
                &verified,
                &SystemLinkStrategy,
            )
            .err()
            .ok_or("expected symlink escape rejection")?;
        assert_eq!(escape_err.code(), ErrorCode::PathTraversalDenied);

        let ws2 = TempDirGuard::new("unix_hostile_dest_ws")?;
        let asset_dir = ws2
            .path()
            .join(".siftrun")
            .join("assets")
            .join("hostile_link");
        std::fs::create_dir_all(&asset_dir)?;
        let secret_outside = outside.path().join("secret.txt");
        std::fs::write(&secret_outside, b"top-secret")?;
        std::os::unix::fs::symlink(&secret_outside, asset_dir.join("weights.bin"))?;
        let hostile_err = manager
            .map_blob_to_workspace(
                ws2.path(),
                "hostile_link",
                "weights.bin",
                &verified,
                &SystemLinkStrategy,
            )
            .err()
            .ok_or("expected hostile symlink rejection")?;
        assert_eq!(hostile_err.code(), ErrorCode::PathTraversalDenied);

        let dangling_dir = ws2
            .path()
            .join(".siftrun")
            .join("assets")
            .join("dangling_link");
        std::fs::create_dir_all(&dangling_dir)?;
        std::os::unix::fs::symlink(
            outside.path().join("does_not_exist.bin"),
            dangling_dir.join("weights.bin"),
        )?;
        let dangling_err = manager
            .map_blob_to_workspace(
                ws2.path(),
                "dangling_link",
                "weights.bin",
                &verified,
                &SystemLinkStrategy,
            )
            .err()
            .ok_or("expected dangling symlink rejection")?;
        assert_eq!(dangling_err.code(), ErrorCode::PathTraversalDenied);

        let valid_dir = ws2
            .path()
            .join(".siftrun")
            .join("assets")
            .join("valid_symlink");
        std::fs::create_dir_all(&valid_dir)?;
        std::os::unix::fs::symlink(&verified.canon_path, valid_dir.join("weights.bin"))?;
        let mapped = manager.map_blob_to_workspace(
            ws2.path(),
            "valid_symlink",
            "weights.bin",
            &verified,
            &SystemLinkStrategy,
        )?;
        assert_eq!(mapped.mode, AssetMappingMode::AlreadyMapped);
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn windows_ntfs_junction_escape_and_reparse_destination_are_rejected()
    -> Result<(), Box<dyn Error>> {
        let ws = TempDirGuard::new("win_junction_ws")?;
        let outside = TempDirGuard::new("win_junction_outside")?;
        let cache = TempDirGuard::new("win_junction_cache")?;
        let payload = b"safe-win-blob".to_vec();
        let sha = sha256_hex(&payload);
        let blob_dir = cache.path().join("assets").join("sha256").join(&sha[..2]);
        std::fs::create_dir_all(&blob_dir)?;
        let blob_path = blob_dir.join(&sha);
        std::fs::write(&blob_path, &payload)?;
        let verified = VerifiedBlob {
            sha256: sha,
            size_bytes: payload.len() as u64,
            canon_path: blob_path.canonicalize()?,
            canon_cache_root: cache.path().canonicalize()?,
        };
        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            ..AssetCacheConfig::default()
        });

        let siftrun_dir = ws.path().join(".siftrun");
        std::fs::create_dir_all(&siftrun_dir)?;
        create_ntfs_junction(&siftrun_dir.join("assets"), outside.path())?;
        let escape_err = manager
            .map_blob_to_workspace(
                ws.path(),
                "escape_id",
                "weights.bin",
                &verified,
                &SystemLinkStrategy,
            )
            .err()
            .ok_or("expected NTFS junction escape rejection")?;
        assert_eq!(escape_err.code(), ErrorCode::PathTraversalDenied);

        let ws2 = TempDirGuard::new("win_reparse_dest_ws")?;
        let asset_dir = ws2
            .path()
            .join(".siftrun")
            .join("assets")
            .join("hostile_junction");
        std::fs::create_dir_all(&asset_dir)?;
        create_ntfs_junction(&asset_dir.join("weights.bin"), outside.path())?;
        let hostile_err = manager
            .map_blob_to_workspace(
                ws2.path(),
                "hostile_junction",
                "weights.bin",
                &verified,
                &SystemLinkStrategy,
            )
            .err()
            .ok_or("expected hostile NTFS junction destination rejection")?;
        assert_eq!(hostile_err.code(), ErrorCode::PathTraversalDenied);

        let dangling_target = TempDirGuard::new("win_dangling_target")?;
        let dangling_dir = ws2
            .path()
            .join(".siftrun")
            .join("assets")
            .join("dangling_junction");
        std::fs::create_dir_all(&dangling_dir)?;
        create_ntfs_junction(&dangling_dir.join("weights.bin"), dangling_target.path())?;
        std::fs::remove_dir_all(dangling_target.path())?;
        let dangling_err = manager
            .map_blob_to_workspace(
                ws2.path(),
                "dangling_junction",
                "weights.bin",
                &verified,
                &SystemLinkStrategy,
            )
            .err()
            .ok_or("expected dangling NTFS junction rejection")?;
        assert_eq!(dangling_err.code(), ErrorCode::PathTraversalDenied);
        Ok(())
    }

    #[test]
    fn duration_max_clamps_safely_without_panic() {
        assert_eq!(
            clamp_download_timeout(Duration::MAX),
            Duration::from_secs(MAX_TIMEOUT_SECS)
        );
        assert_eq!(
            clamp_lock_ttl(Duration::MAX),
            Duration::from_secs(MAX_TIMEOUT_SECS)
        );
        assert_eq!(
            clamp_lock_wait_timeout(Duration::MAX),
            Duration::from_secs(MAX_TIMEOUT_SECS)
        );
        assert_eq!(
            clamp_lock_poll_interval(Duration::MAX),
            Duration::from_secs(1)
        );
        assert!(bounded_std_deadline(Duration::MAX).is_some());
        assert!(bounded_tokio_deadline(Duration::MAX).is_some());
    }

    #[test]
    fn system_curl_downloader_handles_fallback_unavailable_chatty_pipes_and_redaction()
    -> Result<(), Box<dyn Error>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let tmp = TempDirGuard::new("sys_dl")?;

        let missing_dl = SystemCurlDownloader::with_binaries(
            "siftrun_definitely_missing_curl_binary_9999",
            "siftrun_definitely_missing_wget_binary_9999",
        );
        let unavail_err = rt
            .block_on(missing_dl.download(&AssetDownloadRequest {
                url: "https://example.com/file.bin".to_owned(),
                part_path: tmp.path().join("missing.part"),
                timeout: Duration::from_secs(5),
                bearer_token: None,
            }))
            .err()
            .ok_or("expected unavailable downloader error")?;
        assert_eq!(unavail_err.code(), ErrorCode::ExecutionFailure);
        assert!(
            unavail_err
                .to_string()
                .contains("asset_downloader_unavailable:")
        );

        let Some(python_bin) = find_python_binary() else {
            return Ok(());
        };

        let fake_curl_script = tmp.path().join("fake_curl.py");
        let fake_curl_body = [
            "import pathlib, sys, time",
            "args = sys.argv[1:]",
            "assert '--globoff' in args, args",
            "assert '--proto' in args and args[args.index('--proto') + 1] == '=http,https', args",
            "assert '--proto-redir' in args, args",
            "assert len(args) >= 2 and args[-2] == '--', args",
            "out_idx = args.index('--output') + 1",
            "out_path = pathlib.Path(args[out_idx])",
            "cfg = sys.stdin.read() if '--config' in args else ''",
            "url = args[-1]",
            "if 'hang_timeout' in url:",
            "    time.sleep(30)",
            "    sys.exit(0)",
            "if 'fail_with_secret' in url:",
            "    sys.stderr.write(f'error echoing {cfg.strip()}\\n')",
            "    sys.stderr.flush()",
            "    sys.exit(22)",
            "sys.stdout.write(('O' * 1024 + '\\n') * 120)",
            "sys.stderr.write(('E' * 1024 + '\\n') * 120)",
            "sys.stdout.flush()",
            "sys.stderr.flush()",
            "tag = 'AUTH' if 'Authorization: Bearer ' in cfg else 'NOAUTH'",
            "out_path.write_bytes(('OK:' + tag).encode('utf-8'))",
        ]
        .join("\n");
        std::fs::write(&fake_curl_script, fake_curl_body)?;

        let curl_dl = SystemCurlDownloader::with_command_specs(
            vec![
                OsString::from(&python_bin),
                fake_curl_script.clone().into_os_string(),
            ],
            vec![OsString::from("siftrun_missing_wget_9999")],
        );
        let secret = "hf_live_stdin_secret_424242";
        let hf_part = tmp.path().join("hf.part");
        rt.block_on(curl_dl.download(&AssetDownloadRequest {
            url: "https://huggingface.co/org/repo/resolve/main/model.bin".to_owned(),
            part_path: hf_part.clone(),
            timeout: Duration::MAX,
            bearer_token: Some(secret.to_owned()),
        }))?;
        assert_eq!(std::fs::read(&hf_part)?, b"OK:AUTH");

        let leak_err = rt
            .block_on(curl_dl.download(&AssetDownloadRequest {
                url: "https://huggingface.co/org/repo/resolve/main/fail_with_secret.bin".to_owned(),
                part_path: tmp.path().join("fail.part"),
                timeout: Duration::from_secs(10),
                bearer_token: Some(secret.to_owned()),
            }))
            .err()
            .ok_or("expected simulated curl failure")?;
        let leak_msg = leak_err.to_string();
        assert!(leak_msg.contains("error echoing"));
        assert!(leak_msg.contains("[REDACTED]"));
        assert!(!leak_msg.contains(secret));

        let timeout_err = rt
            .block_on(curl_dl.download(&AssetDownloadRequest {
                url: "https://example.com/hang_timeout.bin".to_owned(),
                part_path: tmp.path().join("timeout.part"),
                timeout: Duration::from_millis(200),
                bearer_token: None,
            }))
            .err()
            .ok_or("expected timeout error")?;
        assert_eq!(timeout_err.code(), ErrorCode::ExecutionFailure);
        assert!(timeout_err.to_string().contains("asset_download_timeout:"));

        let fake_wget_script = tmp.path().join("fake_wget.py");
        let wget_invoked_marker = tmp.path().join("wget_was_invoked.marker");
        let fake_wget_body = [
            "import pathlib, sys",
            "args = sys.argv[1:]",
            "assert '--no-verbose' in args, args",
            "assert '--tries=3' in args, args",
            "assert '--timeout=10' in args, args",
            "assert '-c' in args, args",
            "assert len(args) >= 2 and args[-2] == '--', args",
            "assert not any('Authorization' in a for a in args), args",
            "out_idx = args.index('-O') + 1",
            "pathlib.Path(args[out_idx]).write_bytes(b'WGET_FALLBACK_OK')",
        ]
        .join("\n");
        std::fs::write(&fake_wget_script, fake_wget_body)?;
        let fallback_dl = SystemCurlDownloader::with_command_specs(
            vec![OsString::from("siftrun_definitely_missing_curl_9999")],
            vec![
                OsString::from(&python_bin),
                fake_wget_script.into_os_string(),
            ],
        );
        let wget_part = tmp.path().join("wget.part");
        rt.block_on(fallback_dl.download(&AssetDownloadRequest {
            url: "https://example.com/archive.tar".to_owned(),
            part_path: wget_part.clone(),
            timeout: Duration::from_secs(10),
            bearer_token: None,
        }))?;
        assert_eq!(std::fs::read(&wget_part)?, b"WGET_FALLBACK_OK");

        let auth_wget_err = rt
            .block_on(fallback_dl.download(&AssetDownloadRequest {
                url: "https://huggingface.co/org/repo/resolve/main/private.bin".to_owned(),
                part_path: wget_invoked_marker.clone(),
                timeout: Duration::from_secs(10),
                bearer_token: Some(secret.to_owned()),
            }))
            .err()
            .ok_or("expected authenticated wget fallback to fail closed")?;
        assert_eq!(auth_wget_err.code(), ErrorCode::ExecutionFailure);
        assert!(
            auth_wget_err
                .to_string()
                .contains("asset_downloader_unavailable:")
        );
        assert!(!auth_wget_err.to_string().contains(secret));
        assert!(!wget_invoked_marker.exists());
        Ok(())
    }

    #[test]
    fn already_mapped_regular_file_is_not_overwritten_and_same_hash_race_succeeds()
    -> Result<(), Box<dyn Error>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws = TempDirGuard::new("race_ws")?;
        let cache = TempDirGuard::new("race_cache")?;
        let store = InMemoryStore::new();
        let clock = FakeClock::new(50_000);
        let payload = b"shared-content-across-mirrors-payload".to_vec();
        let expected_sha = sha256_hex(&payload);

        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            hf_token_source: HfTokenSource::Explicit(None),
            ..AssetCacheConfig::default()
        });

        let dl1 = RecordingDownloader::new(payload.clone());
        let first = rt.block_on(manager.prefetch_and_map(
            ws.path(),
            &AssetPrefetchRequest {
                asset_id: "mirror_asset_1".to_owned(),
                url: "https://mirror-a.example.com/weights.bin".to_owned(),
                expected_sha256: None,
                filename_override: None,
            },
            &store,
            &clock,
            &dl1,
            &SystemLinkStrategy,
        ))?;
        assert!(!first.cache_hit);
        assert_eq!(first.record.sha256, expected_sha);

        let blob_path = PathBuf::from(&first.record.cache_path);
        let blob_meta = std::fs::symlink_metadata(&blob_path)?;
        assert!(blob_meta.permissions().readonly());

        let ws2 = TempDirGuard::new("race_ws_2")?;
        let existing_dest = ws2
            .path()
            .join(".siftrun")
            .join("assets")
            .join("mirror_asset_2")
            .join("weights.bin");
        let existing_parent = existing_dest.parent().ok_or("missing parent")?;
        std::fs::create_dir_all(existing_parent)?;
        std::fs::write(&existing_dest, &payload)?;

        let dl2 = RecordingDownloader::new(payload.clone());
        let second = rt.block_on(manager.prefetch_and_map(
            ws2.path(),
            &AssetPrefetchRequest {
                asset_id: "mirror_asset_2".to_owned(),
                url: "https://mirror-b.example.com/weights.bin".to_owned(),
                expected_sha256: None,
                filename_override: None,
            },
            &store,
            &clock,
            &dl2,
            &SystemLinkStrategy,
        ))?;
        assert!(!second.cache_hit);
        assert_eq!(second.record.sha256, expected_sha);
        assert_eq!(second.mapping.mode, AssetMappingMode::AlreadyMapped);
        assert_eq!(std::fs::read(&existing_dest)?, payload);

        let mirror_b_hash = sha256_hex(b"https://mirror-b.example.com/weights.bin");
        assert!(
            !cache
                .path()
                .join("tmp")
                .join(format!("{mirror_b_hash}.part"))
                .exists()
        );
        Ok(())
    }

    #[test]
    fn cache_root_symlink_or_junction_subdirs_and_bad_requests_are_rejected()
    -> Result<(), Box<dyn Error>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws = TempDirGuard::new("bad_req_ws")?;
        let cache = TempDirGuard::new("bad_req_cache")?;
        let outside = TempDirGuard::new("bad_req_outside")?;
        let store = InMemoryStore::new();
        let clock = FakeClock::new(60_000);
        let dl = RecordingDownloader::new(b"data".to_vec());

        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            hf_token_source: HfTokenSource::Explicit(None),
            ..AssetCacheConfig::default()
        });

        let bad_url_err = rt
            .block_on(manager.prefetch_and_map(
                ws.path(),
                &AssetPrefetchRequest {
                    asset_id: "bad_url".to_owned(),
                    url: "file:///etc/passwd".to_owned(),
                    expected_sha256: None,
                    filename_override: None,
                },
                &store,
                &clock,
                &dl,
                &SystemLinkStrategy,
            ))
            .err()
            .ok_or("expected invalid URL error")?;
        assert_eq!(bad_url_err.code(), ErrorCode::InvalidInput);

        let bad_filename_err = rt
            .block_on(manager.prefetch_and_map(
                ws.path(),
                &AssetPrefetchRequest {
                    asset_id: "bad_fname".to_owned(),
                    url: "https://example.com/good.bin".to_owned(),
                    expected_sha256: None,
                    filename_override: Some("../escape.bin".to_owned()),
                },
                &store,
                &clock,
                &dl,
                &SystemLinkStrategy,
            ))
            .err()
            .ok_or("expected filename traversal rejection")?;
        assert_eq!(bad_filename_err.code(), ErrorCode::PathTraversalDenied);

        #[cfg(windows)]
        create_ntfs_junction(&cache.path().join("locks"), outside.path())?;
        #[cfg(unix)]
        std::os::unix::fs::symlink(outside.path(), cache.path().join("locks"))?;

        let lock_escape_err = manager
            .acquire_download_lock(
                cache.path(),
                &sha256_hex(b"https://example.com/a.bin"),
                &clock,
            )
            .err()
            .ok_or("expected cache locks symlink/junction rejection")?;
        assert_eq!(lock_escape_err.code(), ErrorCode::PathTraversalDenied);
        Ok(())
    }

    #[test]
    fn contended_lock_waits_and_acquires_after_holder_drops() -> Result<(), Box<dyn Error>> {
        let cache = TempDirGuard::new("wait_lock_cache")?;
        let clock = FakeClock::new(200_000);
        let url_hash = sha256_hex(b"https://example.com/contended.bin");

        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            lock_ttl: Duration::from_secs(30),
            lock_wait_timeout: Duration::from_secs(5),
            lock_poll_interval: Duration::from_millis(10),
            ..AssetCacheConfig::default()
        });

        let guard1 = manager.acquire_download_lock(cache.path(), &url_hash, &clock)?;
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            drop(guard1);
        });

        let guard2 = manager.acquire_download_lock(cache.path(), &url_hash, &clock)?;
        let _ = releaser.join();
        assert!(guard2.lock_path().exists());
        drop(guard2);
        assert!(
            !cache
                .path()
                .join("locks")
                .join(format!("{url_hash}.lock"))
                .exists()
        );
        Ok(())
    }

    #[test]
    fn existing_destination_integrity_and_hardlink_upgrade_fail_closed()
    -> Result<(), Box<dyn Error>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws = TempDirGuard::new("b1_integrity_ws")?;
        let cache = TempDirGuard::new("b1_integrity_cache")?;
        let store = InMemoryStore::new();
        let clock = FakeClock::new(300_000);
        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            hf_token_source: HfTokenSource::Explicit(None),
            ..AssetCacheConfig::default()
        });

        let expected_payload = b"verified-asset-payload-35-bytes-ok!".to_vec();
        assert_eq!(expected_payload.len(), 35);
        let expected_sha = sha256_hex(&expected_payload);

        let matching_dest = ws
            .path()
            .join(".siftrun")
            .join("assets")
            .join("matching_existing")
            .join("weights.bin");
        std::fs::create_dir_all(matching_dest.parent().ok_or("missing parent")?)?;
        std::fs::write(&matching_dest, &expected_payload)?;
        let dl_match = RecordingDownloader::new(expected_payload.clone());
        let ok_res = rt.block_on(manager.prefetch_and_map(
            ws.path(),
            &AssetPrefetchRequest {
                asset_id: "matching_existing".to_owned(),
                url: "https://example.com/models/weights.bin".to_owned(),
                expected_sha256: Some(expected_sha.clone()),
                filename_override: None,
            },
            &store,
            &clock,
            &dl_match,
            &SystemLinkStrategy,
        ))?;
        assert_eq!(ok_res.mapping.mode, AssetMappingMode::AlreadyMapped);
        assert_eq!(ok_res.mapping.sha256, expected_sha);
        assert_eq!(ok_res.mapping.size_bytes, 35);
        assert_eq!(std::fs::read(&matching_dest)?, expected_payload);

        let poisoned_bytes = b"POISONED_WRONG_BYTES".to_vec();
        assert_eq!(poisoned_bytes.len(), 20);
        let poisoned_dest = ws
            .path()
            .join(".siftrun")
            .join("assets")
            .join("poisoned_existing")
            .join("weights.bin");
        std::fs::create_dir_all(poisoned_dest.parent().ok_or("missing parent")?)?;
        std::fs::write(&poisoned_dest, &poisoned_bytes)?;
        let dl_poison = RecordingDownloader::new(expected_payload.clone());
        let poison_err = rt
            .block_on(manager.prefetch_and_map(
                ws.path(),
                &AssetPrefetchRequest {
                    asset_id: "poisoned_existing".to_owned(),
                    url: "https://example.com/models/weights.bin".to_owned(),
                    expected_sha256: Some(expected_sha),
                    filename_override: None,
                },
                &store,
                &clock,
                &dl_poison,
                &SystemLinkStrategy,
            ))
            .err()
            .ok_or("expected poisoned existing file rejection")?;
        assert_eq!(poison_err.code(), ErrorCode::StorageFailure);
        assert!(
            poison_err
                .to_string()
                .contains("existing_asset_checksum_mismatch:")
        );
        assert_eq!(std::fs::read(&poisoned_dest)?, poisoned_bytes);

        let hardlink_only = MockLinkStrategy::new(false, true);
        let v1_payload = b"checkpoint-v1-contents".to_vec();
        let v1_sha = sha256_hex(&v1_payload);
        let v2_payload = b"checkpoint-v2-upgraded-contents".to_vec();
        let v2_sha = sha256_hex(&v2_payload);

        let dl_v1 = RecordingDownloader::new(v1_payload.clone());
        let v1_out = rt.block_on(manager.prefetch_and_map(
            ws.path(),
            &AssetPrefetchRequest {
                asset_id: "upgraded_model".to_owned(),
                url: "https://example.com/v1/model.bin".to_owned(),
                expected_sha256: Some(v1_sha.clone()),
                filename_override: None,
            },
            &store,
            &clock,
            &dl_v1,
            &hardlink_only,
        ))?;
        assert_eq!(v1_out.mapping.mode, AssetMappingMode::Hardlink);
        assert_eq!(v1_out.mapping.sha256, v1_sha);

        let dl_v2 = RecordingDownloader::new(v2_payload);
        let upgrade_err = rt
            .block_on(manager.prefetch_and_map(
                ws.path(),
                &AssetPrefetchRequest {
                    asset_id: "upgraded_model".to_owned(),
                    url: "https://example.com/v2/model.bin".to_owned(),
                    expected_sha256: Some(v2_sha),
                    filename_override: None,
                },
                &store,
                &clock,
                &dl_v2,
                &hardlink_only,
            ))
            .err()
            .ok_or("expected v1->v2 upgrade checksum mismatch failure")?;
        assert_eq!(upgrade_err.code(), ErrorCode::StorageFailure);
        assert!(
            upgrade_err
                .to_string()
                .contains("existing_asset_checksum_mismatch:")
        );
        let mapped_disk_path = ws
            .path()
            .join(".siftrun")
            .join("assets")
            .join("upgraded_model")
            .join("model.bin");
        assert_eq!(std::fs::read(&mapped_disk_path)?, v1_payload);
        Ok(())
    }

    #[test]
    fn curl_and_wget_invocations_enforce_globoff_proto_redir_and_auth_fail_closed()
    -> Result<(), Box<dyn Error>> {
        let https_urls = [
            "https://example.com/download?filter[a]=1",
            "https://example.com/files/shard_[0-1].bin",
            "https://example.com/files/{a,b}.bin",
        ];
        for url in https_urls {
            let normalized = validate_asset_url(url)?;
            let inv = build_curl_invocation(
                &normalized,
                Path::new("part.bin"),
                Duration::from_secs(1800),
                None,
            )?;
            let args: Vec<String> = inv
                .args
                .iter()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            assert!(args.contains(&"--globoff".to_owned()), "{args:?}");
            let proto_pos = args
                .iter()
                .position(|a| a == "--proto")
                .ok_or("missing --proto")?;
            assert_eq!(
                args.get(proto_pos + 1).map(String::as_str),
                Some("=http,https")
            );
            let redir_pos = args
                .iter()
                .position(|a| a == "--proto-redir")
                .ok_or("missing --proto-redir")?;
            assert_eq!(args.get(redir_pos + 1).map(String::as_str), Some("=https"));
            assert_eq!(args.get(args.len() - 2).map(String::as_str), Some("--"));
            assert_eq!(args.last().map(String::as_str), Some(normalized.as_str()));
        }

        let http_url = validate_asset_url("http://127.0.0.1:8080/download?filter[a]=1")?;
        let http_inv = build_curl_invocation(
            &http_url,
            Path::new("part.bin"),
            Duration::from_secs(120),
            None,
        )?;
        let http_args: Vec<String> = http_inv
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(http_args.contains(&"--globoff".to_owned()));
        let http_redir_pos = http_args
            .iter()
            .position(|a| a == "--proto-redir")
            .ok_or("missing --proto-redir")?;
        assert_eq!(
            http_args.get(http_redir_pos + 1).map(String::as_str),
            Some("=http,https")
        );
        assert_eq!(
            http_args.get(http_args.len() - 2).map(String::as_str),
            Some("--")
        );
        assert_eq!(
            http_args.last().map(String::as_str),
            Some(http_url.as_str())
        );

        let auth_wget_err = build_wget_invocation(
            "https://huggingface.co/org/repo/resolve/main/model.bin",
            Path::new("part.bin"),
            Duration::from_secs(60),
            Some("hf_valid_token_123"),
        )
        .err()
        .ok_or("expected authenticated wget invocation to fail closed")?;
        assert_eq!(auth_wget_err.code(), ErrorCode::ExecutionFailure);
        assert!(
            auth_wget_err
                .to_string()
                .contains("asset_downloader_unavailable:")
        );
        assert!(!auth_wget_err.to_string().contains("hf_valid_token_123"));

        let unauth_wget = build_wget_invocation(
            "https://example.com/files/shard_[0-1].bin",
            Path::new("part.bin"),
            Duration::MAX,
            None,
        )?;
        let wget_args: Vec<String> = unauth_wget
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(wget_args.contains(&"--no-verbose".to_owned()));
        assert!(wget_args.contains(&"--tries=3".to_owned()));
        assert!(wget_args.contains(&format!("--timeout={MAX_TIMEOUT_SECS}")));
        assert!(wget_args.contains(&"-c".to_owned()));
        assert!(wget_args.contains(&"-O".to_owned()));
        assert_eq!(
            wget_args.get(wget_args.len() - 2).map(String::as_str),
            Some("--")
        );
        assert_eq!(
            wget_args.last().map(String::as_str),
            Some("https://example.com/files/shard_[0-1].bin")
        );
        Ok(())
    }

    #[test]
    fn hf_token_validation_rejects_unsafe_chars_and_redacts_all_core_error_variants()
    -> Result<(), Box<dyn Error>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let ws = TempDirGuard::new("b4_redact_ws")?;
        let cache = TempDirGuard::new("b4_redact_cache")?;
        let store = InMemoryStore::new();
        let clock = FakeClock::new(400_000);
        let hf_url = "https://huggingface.co/org/repo/resolve/main/model.bin";

        let invalid_tokens = [
            ("", ""),
            ("   ", "   "),
            ("hf_with space_LEAK1", "LEAK1"),
            (" hf_leading_LEAK2", "LEAK2"),
            ("hf_tab\tLEAK3", "LEAK3"),
            ("hf_quote\"LEAK4", "LEAK4"),
            ("hf_backslash\\LEAK5", "LEAK5"),
            ("hf_mix\"LEAK6\\end", "LEAK6"),
            ("hf_single'LEAK7", "LEAK7"),
            ("hf_semi;LEAK8", "LEAK8"),
            ("hf_comma,LEAK9", "LEAK9"),
            ("hf_lf\nLEAK10", "LEAK10"),
            ("hf_cr\rLEAK11", "LEAK11"),
            ("hf_nul\0LEAK12", "LEAK12"),
            ("hf_utf8_\u{00e9}_LEAK13", "LEAK13"),
        ];
        for (bad_token, marker) in invalid_tokens {
            let v_err = validate_hf_token(bad_token)
                .err()
                .ok_or("expected invalid token rejection")?;
            assert_eq!(v_err.code(), ErrorCode::InvalidInput);
            if !marker.is_empty() {
                assert!(!v_err.to_string().contains(marker));
            }
            let r_err = resolve_hf_token_for_url(
                hf_url,
                &HfTokenSource::Explicit(Some(bad_token.to_owned())),
            )
            .err()
            .ok_or("expected resolve_hf_token_for_url rejection")?;
            assert_eq!(r_err.code(), ErrorCode::InvalidInput);
            if !marker.is_empty() {
                assert!(!r_err.to_string().contains(marker));
            }
            let f_err = format_curl_auth_config(bad_token)
                .err()
                .ok_or("expected format_curl_auth_config rejection")?;
            assert_eq!(f_err.code(), ErrorCode::InvalidInput);
            if !marker.is_empty() {
                assert!(!f_err.to_string().contains(marker));
            }
        }

        let tricky_raw = "abc\"LEAKED_SUFFIX\\end";
        let tricky_escaped_line =
            "error echoing header = \"Authorization: Bearer abc\\\"LEAKED_SUFFIX\\\\end\"";
        let redacted_with_secret = redact_secrets(tricky_escaped_line, Some(tricky_raw));
        assert!(!redacted_with_secret.contains("LEAKED_SUFFIX"));
        assert!(!redacted_with_secret.contains("\\end"));
        assert!(redacted_with_secret.contains("[REDACTED]"));

        let redacted_without_secret = redact_secrets(tricky_escaped_line, None);
        assert!(!redacted_without_secret.contains("LEAKED_SUFFIX"));
        assert!(!redacted_without_secret.contains("\\end"));
        assert!(redacted_without_secret.contains("[REDACTED]"));

        let secret = "hf_valid_secret_token_xyz_999";
        let all_variants = [
            CoreError::InvalidInput(format!("bad input {secret}")),
            CoreError::PathTraversalDenied(format!("denied Authorization: Bearer {secret}")),
            CoreError::NotFound(format!("missing {secret}")),
            CoreError::InvalidStateTransition {
                from: format!("from_{secret}"),
                to: format!("to_{secret}"),
                reason: format!("Bearer {secret}"),
            },
            CoreError::StorageFailure(format!("storage {secret}")),
            CoreError::ExecutionFailure(format!("exec Authorization: Bearer {secret}")),
            CoreError::ExecutionTimeout { timeout_secs: 30 },
            CoreError::AuditorUnavailable(format!("auditor {secret}")),
            CoreError::EnvelopeOverflow(format!("overflow {secret}")),
            CoreError::ResourceBusy(format!("busy {secret}")),
            CoreError::InternalError(format!("internal {secret}")),
        ];

        for variant in &all_variants {
            let redacted = redact_core_error(variant.clone(), Some(secret));
            assert!(
                !redacted.to_string().contains(secret),
                "secret leaked in variant {redacted:?}"
            );
        }

        let manager = AssetCacheManager::new(AssetCacheConfig {
            cache_root_override: Some(cache.path().to_path_buf()),
            hf_token_source: HfTokenSource::Explicit(Some(secret.to_owned())),
            ..AssetCacheConfig::default()
        });
        let strategy = MockLinkStrategy::new(true, true);
        for (idx, variant) in all_variants.into_iter().enumerate() {
            let dl = RecordingDownloader::failing_error(variant);
            let err = rt
                .block_on(manager.prefetch_and_map(
                    ws.path(),
                    &AssetPrefetchRequest {
                        asset_id: format!("redact_variant_{idx}"),
                        url: format!("https://huggingface.co/org/repo/resolve/main/v_{idx}.bin"),
                        expected_sha256: None,
                        filename_override: None,
                    },
                    &store,
                    &clock,
                    &dl,
                    &strategy,
                ))
                .err()
                .ok_or("expected downloader error")?;
            assert!(
                !err.to_string().contains(secret),
                "prefetch_and_map leaked secret in error variant: {err:?}"
            );
        }
        Ok(())
    }
}
