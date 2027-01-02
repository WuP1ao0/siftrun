use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::hash::{BuildHasher, RandomState};
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use siftrun_core::{
    CoreError, ExperimentId, GPU_LEASE_TTL_MS, GpuDevice, GpuInventory, GpuLeaseView, GpuPolicy,
    sha256_hex,
};

pub const MAX_LOCK_FILE_BYTES: usize = 4096;

const MAX_LOCK_READ_BYTES: u64 = (MAX_LOCK_FILE_BYTES as u64) + 1;
const MAX_SANITIZED_UUID_LEN: usize = 96;
const UUID_HASH_SUFFIX_LEN: usize = 12;
const IDLE_UTILIZATION_THRESHOLD_PCT: u32 = 20;
const LOCK_FILE_PREFIX: &str = "gpu-";
const LOCK_FILE_SUFFIX: &str = ".lock";
const RECLAIM_GUARD_SUFFIX: &str = ".reclaim";
const RECLAIM_GUARD_TTL: Duration = Duration::from_secs(5);
const MAX_TEMP_ALLOC_ATTEMPTS: usize = 32;
const MAX_FS_CONTENTION_ATTEMPTS: usize = 12;
const FS_CONTENTION_RETRY_DELAY: Duration = Duration::from_millis(2);
const FALLBACK_TTL_MS: u64 = 120_000;
const CONFLICTING_GPU_ENV_VARS: [&str; 3] = [
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
];

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GpuLeaseRecord {
    pub exp_id: ExperimentId,
    pub gpu_uuid: String,
    pub gpu_index: u32,
    pub pid: u32,
    pub acquired_at_ms: i64,
    pub lease_expires_at_ms: i64,
}

impl GpuLeaseRecord {
    pub fn to_view(&self) -> GpuLeaseView {
        GpuLeaseView {
            exp_id: self.exp_id.clone(),
            gpu_uuid: self.gpu_uuid.clone(),
            gpu_index: self.gpu_index,
            pid: Some(self.pid),
            acquired_at_ms: self.acquired_at_ms,
            lease_expires_at_ms: self.lease_expires_at_ms,
        }
    }
}

impl From<GpuLeaseRecord> for GpuLeaseView {
    fn from(record: GpuLeaseRecord) -> Self {
        Self {
            exp_id: record.exp_id,
            gpu_uuid: record.gpu_uuid,
            gpu_index: record.gpu_index,
            pid: Some(record.pid),
            acquired_at_ms: record.acquired_at_ms,
            lease_expires_at_ms: record.lease_expires_at_ms,
        }
    }
}

impl From<&GpuLeaseRecord> for GpuLeaseView {
    fn from(record: &GpuLeaseRecord) -> Self {
        record.to_view()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuLeaseAcquisition {
    NotRequested,
    Acquired(GpuLeaseView),
    Busy,
    InsufficientVram { required_mb: u64, max_total_mb: u64 },
    DegradedNoGpu { reason: String },
}

#[derive(Debug)]
pub struct GpuLeaseManager {
    workspace_root: PathBuf,
    locks_dir: PathBuf,
    nonce: AtomicU64,
}

enum LockFileState {
    Missing,
    Active(GpuLeaseRecord),
    FreshUnreadable,
    Reclaimable,
}

struct ReclaimGuard {
    path: PathBuf,
}

struct BoundedLockRead {
    bytes: Vec<u8>,
    modified: Option<SystemTime>,
}

impl Drop for ReclaimGuard {
    fn drop(&mut self) {
        let _ = remove_file_if_exists(&self.path);
    }
}

pub fn sanitize_gpu_uuid(gpu_uuid: &str) -> Result<String, CoreError> {
    if gpu_uuid.trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "gpu_uuid must not be empty".to_owned(),
        ));
    }
    let mut cleaned = String::with_capacity(gpu_uuid.len().min(MAX_SANITIZED_UUID_LEN));
    let mut transformed = false;
    for byte in gpu_uuid.bytes() {
        if byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_' || byte == b'-' {
            cleaned.push(char::from(byte));
        } else if byte.is_ascii_uppercase() {
            cleaned.push(char::from(byte.to_ascii_lowercase()));
            transformed = true;
        } else {
            transformed = true;
        }
    }
    if !transformed && cleaned.len() <= MAX_SANITIZED_UUID_LEN {
        return Ok(cleaned);
    }
    let digest = sha256_hex(gpu_uuid.as_bytes());
    let suffix = digest
        .get(..UUID_HASH_SUFFIX_LEN)
        .unwrap_or(digest.as_str());
    let max_prefix = MAX_SANITIZED_UUID_LEN.saturating_sub(UUID_HASH_SUFFIX_LEN + 1);
    cleaned.truncate(max_prefix);
    if cleaned.is_empty() {
        Ok(suffix.to_owned())
    } else {
        Ok(format!("{cleaned}-{suffix}"))
    }
}

pub fn inject_gpu_env(
    env: &mut BTreeMap<String, String>,
    policy: &GpuPolicy,
    leased_index: Option<u32>,
) -> Result<(), CoreError> {
    if *policy == GpuPolicy::None {
        return Ok(());
    }
    for canonical in CONFLICTING_GPU_ENV_VARS {
        if env.keys().any(|key| key.eq_ignore_ascii_case(canonical)) {
            return Err(CoreError::InvalidInput(format!(
                "{canonical} conflicts with gpu_policy"
            )));
        }
    }
    if let Some(index) = leased_index {
        let value = index.to_string();
        env.insert("CUDA_VISIBLE_DEVICES".to_owned(), value.clone());
        env.insert("HIP_VISIBLE_DEVICES".to_owned(), value.clone());
        env.insert("ROCR_VISIBLE_DEVICES".to_owned(), value);
    }
    Ok(())
}

fn io_storage_error(context: &str, err: std::io::Error) -> CoreError {
    CoreError::StorageFailure(format!("{context}: {err}"))
}

#[cfg(windows)]
fn is_transient_fs_contention(err: &std::io::Error) -> bool {
    err.kind() == ErrorKind::PermissionDenied || matches!(err.raw_os_error(), Some(5 | 32))
}

#[cfg(not(windows))]
fn is_transient_fs_contention(err: &std::io::Error) -> bool {
    err.kind() == ErrorKind::PermissionDenied
}

fn lease_ttl_ms() -> i64 {
    if GPU_LEASE_TTL_MS > 0 {
        GPU_LEASE_TTL_MS
    } else {
        i64::try_from(FALLBACK_TTL_MS).unwrap_or(120_000)
    }
}

fn lease_expiry_ms(now_ms: i64) -> i64 {
    now_ms.saturating_add(lease_ttl_ms())
}

fn lease_ttl_duration() -> Duration {
    Duration::from_millis(u64::try_from(lease_ttl_ms()).unwrap_or(FALLBACK_TTL_MS))
}

fn is_valid_lock_filename(file_name: &str) -> bool {
    if file_name.len() <= LOCK_FILE_PREFIX.len() + LOCK_FILE_SUFFIX.len() {
        return false;
    }
    if !file_name.starts_with(LOCK_FILE_PREFIX) || !file_name.ends_with(LOCK_FILE_SUFFIX) {
        return false;
    }
    if file_name.contains("..")
        || file_name.contains('/')
        || file_name.contains('\\')
        || file_name.contains('\0')
        || file_name.contains(".stale.")
        || file_name.contains(".tmp.")
        || file_name.contains(RECLAIM_GUARD_SUFFIX)
    {
        return false;
    }
    let mut components = Path::new(file_name).components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

fn sort_ranked_devices(devices: &mut [&GpuDevice]) {
    devices.sort_by(|left, right| {
        let left_idle = left.utilization_pct.unwrap_or(0) <= IDLE_UTILIZATION_THRESHOLD_PCT;
        let right_idle = right.utilization_pct.unwrap_or(0) <= IDLE_UTILIZATION_THRESHOLD_PCT;
        right_idle
            .cmp(&left_idle)
            .then_with(|| right.vram_free_mb.cmp(&left.vram_free_mb))
            .then_with(|| left.index.cmp(&right.index))
            .then_with(|| left.uuid.cmp(&right.uuid))
    });
}

fn serialize_lease_record(record: &GpuLeaseRecord) -> Result<Vec<u8>, CoreError> {
    let payload = serde_json::to_vec(record)
        .map_err(|err| CoreError::StorageFailure(format!("serialize gpu lease record: {err}")))?;
    if payload.len() > MAX_LOCK_FILE_BYTES {
        return Err(CoreError::StorageFailure(format!(
            "serialized gpu lease record exceeds {MAX_LOCK_FILE_BYTES} bytes"
        )));
    }
    Ok(payload)
}

fn is_link_path(path: &Path, file_type: std::fs::FileType) -> bool {
    file_type.is_symlink() || std::fs::read_link(path).is_ok()
}

fn verify_contained_directory(
    dir: &Path,
    canon_root: &Path,
    expected_depth_delta: usize,
    label: &str,
) -> Result<PathBuf, CoreError> {
    let meta = std::fs::symlink_metadata(dir)
        .map_err(|err| io_storage_error(&format!("stat {label}"), err))?;
    let file_type = meta.file_type();
    if is_link_path(dir, file_type) {
        return Err(CoreError::PathTraversalDenied(format!(
            "{label} must not be a symlink or junction"
        )));
    }
    if !file_type.is_dir() {
        return Err(CoreError::StorageFailure(format!(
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
            "{label} escaped workspace root"
        )));
    }
    Ok(canon_dir)
}

fn ensure_contained_directory(
    dir: &Path,
    canon_root: &Path,
    expected_depth_delta: usize,
    label: &str,
) -> Result<PathBuf, CoreError> {
    match std::fs::symlink_metadata(dir) {
        Ok(_) => verify_contained_directory(dir, canon_root, expected_depth_delta, label),
        Err(err) if err.kind() == ErrorKind::NotFound => {
            match std::fs::create_dir(dir) {
                Ok(()) => {}
                Err(create_err) if create_err.kind() == ErrorKind::AlreadyExists => {}
                Err(create_err) => {
                    return Err(io_storage_error(&format!("create {label}"), create_err));
                }
            }
            verify_contained_directory(dir, canon_root, expected_depth_delta, label)
        }
        Err(err) => Err(io_storage_error(&format!("stat {label}"), err)),
    }
}

fn check_regular_lock_file_or_absent(path: &Path) -> Result<bool, CoreError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            let file_type = meta.file_type();
            if is_link_path(path, file_type) {
                return Err(CoreError::PathTraversalDenied(
                    "gpu lease lock path must not be a symlink".to_owned(),
                ));
            }
            if !file_type.is_file() {
                return Err(CoreError::PathTraversalDenied(
                    "gpu lease lock path must be a regular file".to_owned(),
                ));
            }
            Ok(true)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) if is_transient_fs_contention(&err) => Ok(true),
        Err(err) => Err(io_storage_error("stat gpu lease lock file", err)),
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
            Err(err) => return Err(io_storage_error("open gpu lease lock file", err)),
        };
        let modified = file.metadata().ok().and_then(|meta| meta.modified().ok());
        let mut bytes = Vec::new();
        file.take(MAX_LOCK_READ_BYTES)
            .read_to_end(&mut bytes)
            .map_err(|err| io_storage_error("read gpu lease lock file", err))?;
        return Ok(Some(BoundedLockRead { bytes, modified }));
    }
    match last_err {
        Some(err) => Err(io_storage_error("open gpu lease lock file", err)),
        None => Ok(None),
    }
}

fn parse_valid_lease_record(bytes: &[u8]) -> Option<GpuLeaseRecord> {
    if bytes.is_empty() || bytes.len() > MAX_LOCK_FILE_BYTES {
        return None;
    }
    let record: GpuLeaseRecord = serde_json::from_slice(bytes).ok()?;
    if record.gpu_uuid.trim().is_empty() {
        return None;
    }
    Some(record)
}

fn is_mtime_older_than(modified: Option<SystemTime>, threshold: Duration) -> bool {
    modified
        .and_then(|mtime| SystemTime::now().duration_since(mtime).ok())
        .is_some_and(|age| age >= threshold)
}

fn classify_lock_file<F>(
    path: &Path,
    now_ms: i64,
    terminal_check: &F,
) -> Result<LockFileState, CoreError>
where
    F: Fn(&ExperimentId) -> bool,
{
    let Some(read) = read_bounded_lock_file(path)? else {
        return Ok(LockFileState::Missing);
    };
    if let Some(record) = parse_valid_lease_record(&read.bytes) {
        if record.lease_expires_at_ms <= now_ms || terminal_check(&record.exp_id) {
            return Ok(LockFileState::Reclaimable);
        }
        return Ok(LockFileState::Active(record));
    }
    if is_mtime_older_than(read.modified, lease_ttl_duration()) {
        Ok(LockFileState::Reclaimable)
    } else {
        Ok(LockFileState::FreshUnreadable)
    }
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
            Err(err) => return Err(io_storage_error("create gpu lease lock file", err)),
        };
        if let Err(err) = file.write_all(payload).and_then(|()| file.flush()) {
            drop(file);
            let _ = remove_file_if_exists(path);
            return Err(io_storage_error("write gpu lease lock file", err));
        }
        drop(file);
        return Ok(true);
    }
    match last_err {
        Some(err) => Err(io_storage_error("create gpu lease lock file", err)),
        None => Ok(false),
    }
}

fn remove_file_if_exists(path: &Path) -> Result<(), CoreError> {
    let mut last_err: Option<std::io::Error> = None;
    for attempt in 0..MAX_FS_CONTENTION_ATTEMPTS {
        match std::fs::remove_file(path) {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
            Err(err) if is_transient_fs_contention(&err) => {
                last_err = Some(err);
                if attempt + 1 < MAX_FS_CONTENTION_ATTEMPTS {
                    std::thread::sleep(FS_CONTENTION_RETRY_DELAY);
                }
            }
            Err(err) => return Err(io_storage_error("remove gpu lease file", err)),
        }
    }
    match last_err {
        Some(err) => Err(io_storage_error("remove gpu lease file", err)),
        None => Ok(()),
    }
}

fn rename_replacing_lock(tmp_path: &Path, lock_path: &Path) -> Result<(), CoreError> {
    let mut last_err: Option<std::io::Error> = None;
    for attempt in 0..MAX_FS_CONTENTION_ATTEMPTS {
        match std::fs::rename(tmp_path, lock_path) {
            Ok(()) => return Ok(()),
            Err(err) if is_transient_fs_contention(&err) => {
                last_err = Some(err);
                if attempt + 1 < MAX_FS_CONTENTION_ATTEMPTS {
                    std::thread::sleep(FS_CONTENTION_RETRY_DELAY);
                }
            }
            Err(err) => {
                let _ = remove_file_if_exists(tmp_path);
                return Err(io_storage_error("replace gpu lease lock file", err));
            }
        }
    }
    let _ = remove_file_if_exists(tmp_path);
    match last_err {
        Some(err) => Err(io_storage_error("replace gpu lease lock file", err)),
        None => Err(CoreError::StorageFailure(
            "replace gpu lease lock file failed".to_owned(),
        )),
    }
}

impl GpuLeaseManager {
    pub fn new(workspace_root: impl AsRef<Path>) -> Self {
        let initial_nonce = RandomState::new().hash_one(0u64);
        let workspace_root = workspace_root.as_ref().to_path_buf();
        let locks_dir = workspace_root.join(".siftrun").join("locks");
        Self {
            workspace_root,
            locks_dir,
            nonce: AtomicU64::new(initial_nonce),
        }
    }

    pub fn locks_dir(&self) -> &Path {
        self.locks_dir.as_path()
    }

    pub fn lock_path_for_uuid(&self, gpu_uuid: &str) -> Result<PathBuf, CoreError> {
        let sanitized = sanitize_gpu_uuid(gpu_uuid)?;
        let file_name = format!("{LOCK_FILE_PREFIX}{sanitized}{LOCK_FILE_SUFFIX}");
        if !is_valid_lock_filename(&file_name) {
            return Err(CoreError::PathTraversalDenied(format!(
                "invalid gpu lease lock filename: {file_name}"
            )));
        }
        let path = self.locks_dir.join(&file_name);
        if path.parent() != Some(self.locks_dir.as_path())
            || path.file_name().and_then(|name| name.to_str()) != Some(file_name.as_str())
        {
            return Err(CoreError::PathTraversalDenied(
                "gpu lease lock path escaped locks directory".to_owned(),
            ));
        }
        Ok(path)
    }

    pub fn inject_gpu_env(
        env: &mut BTreeMap<String, String>,
        policy: &GpuPolicy,
        leased_index: Option<u32>,
    ) -> Result<(), CoreError> {
        inject_gpu_env(env, policy, leased_index)
    }

    fn siftrun_dir(&self) -> PathBuf {
        self.workspace_root.join(".siftrun")
    }

    fn ensure_locks_dir(&self) -> Result<PathBuf, CoreError> {
        match std::fs::symlink_metadata(&self.workspace_root) {
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::NotFound => {
                std::fs::create_dir_all(&self.workspace_root)
                    .map_err(|create_err| io_storage_error("create workspace root", create_err))?;
            }
            Err(err) => return Err(io_storage_error("stat workspace root", err)),
        }
        let canon_root = std::fs::canonicalize(&self.workspace_root)
            .map_err(|err| io_storage_error("canonicalize workspace root", err))?;
        let siftrun_dir = self.siftrun_dir();
        let _ = ensure_contained_directory(&siftrun_dir, &canon_root, 1, ".siftrun directory")?;
        ensure_contained_directory(&self.locks_dir, &canon_root, 2, "gpu locks directory")
    }

    fn verify_existing_locks_dir(&self) -> Result<Option<PathBuf>, CoreError> {
        match std::fs::symlink_metadata(&self.workspace_root) {
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(io_storage_error("stat workspace root", err)),
        }
        let canon_root = std::fs::canonicalize(&self.workspace_root)
            .map_err(|err| io_storage_error("canonicalize workspace root", err))?;
        let siftrun_dir = self.siftrun_dir();
        match std::fs::symlink_metadata(&siftrun_dir) {
            Ok(_) => {
                let _ =
                    verify_contained_directory(&siftrun_dir, &canon_root, 1, ".siftrun directory")?;
            }
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(io_storage_error("stat .siftrun directory", err)),
        }
        match std::fs::symlink_metadata(&self.locks_dir) {
            Ok(_) => {
                let canon_locks = verify_contained_directory(
                    &self.locks_dir,
                    &canon_root,
                    2,
                    "gpu locks directory",
                )?;
                Ok(Some(canon_locks))
            }
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
            Err(err) => Err(io_storage_error("stat gpu locks directory", err)),
        }
    }

    fn reclaim_guard_path(&self, lock_path: &Path) -> Result<PathBuf, CoreError> {
        let lock_name = lock_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                CoreError::PathTraversalDenied("gpu lease lock filename is invalid".to_owned())
            })?;
        let candidate_name = format!("{lock_name}{RECLAIM_GUARD_SUFFIX}");
        let candidate_path = self.locks_dir.join(&candidate_name);
        if candidate_path.parent() != Some(self.locks_dir.as_path()) {
            return Err(CoreError::PathTraversalDenied(
                "gpu lease reclaim guard path escaped locks directory".to_owned(),
            ));
        }
        Ok(candidate_path)
    }

    fn try_acquire_reclaim_guard(
        &self,
        lock_path: &Path,
    ) -> Result<Option<ReclaimGuard>, CoreError> {
        let guard_path = self.reclaim_guard_path(lock_path)?;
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
                            let file_type = meta.file_type();
                            if is_link_path(&guard_path, file_type) || !file_type.is_file() {
                                return Err(CoreError::PathTraversalDenied(
                                    "gpu lease reclaim guard must be a regular file".to_owned(),
                                ));
                            }
                            if retry == 0
                                && is_mtime_older_than(meta.modified().ok(), RECLAIM_GUARD_TTL)
                            {
                                let stale_guard = self.unique_sibling_path(&guard_path, "stale")?;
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
                    if let Ok(meta) = std::fs::symlink_metadata(&guard_path) {
                        let file_type = meta.file_type();
                        if is_link_path(&guard_path, file_type) || !file_type.is_file() {
                            return Err(CoreError::PathTraversalDenied(
                                "gpu lease reclaim guard must be a regular file".to_owned(),
                            ));
                        }
                    }
                    return Ok(None);
                }
                Err(err) => {
                    return Err(io_storage_error("create gpu lease reclaim guard", err));
                }
            }
        }
        Ok(None)
    }

    fn acquire_reclaim_guard_with_retry(
        &self,
        lock_path: &Path,
    ) -> Result<Option<ReclaimGuard>, CoreError> {
        for attempt in 0..MAX_FS_CONTENTION_ATTEMPTS {
            if let Some(guard) = self.try_acquire_reclaim_guard(lock_path)? {
                return Ok(Some(guard));
            }
            if attempt + 1 < MAX_FS_CONTENTION_ATTEMPTS {
                std::thread::sleep(FS_CONTENTION_RETRY_DELAY);
            }
        }
        Ok(None)
    }

    fn unique_sibling_path(&self, lock_path: &Path, tag: &str) -> Result<PathBuf, CoreError> {
        let lock_name = lock_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                CoreError::PathTraversalDenied("gpu lease lock filename is invalid".to_owned())
            })?;
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        for _ in 0..MAX_TEMP_ALLOC_ATTEMPTS {
            let seq = self.nonce.fetch_add(1, Ordering::Relaxed);
            let candidate_name = format!("{lock_name}.{tag}.{pid}.{nanos}.{seq}");
            let candidate_path = self.locks_dir.join(&candidate_name);
            if candidate_path.parent() != Some(self.locks_dir.as_path()) {
                return Err(CoreError::PathTraversalDenied(
                    "gpu lease sibling path escaped locks directory".to_owned(),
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
            "failed to allocate unique gpu lease sibling path".to_owned(),
        ))
    }

    fn create_unique_temp_file(&self, lock_path: &Path) -> Result<(PathBuf, File), CoreError> {
        let lock_name = lock_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                CoreError::PathTraversalDenied("gpu lease lock filename is invalid".to_owned())
            })?;
        let pid = std::process::id();
        let mut last_err: Option<std::io::Error> = None;
        for _ in 0..MAX_TEMP_ALLOC_ATTEMPTS {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos());
            let seq = self.nonce.fetch_add(1, Ordering::Relaxed);
            let candidate_name = format!("{lock_name}.tmp.{pid}.{nanos}.{seq}");
            let candidate_path = self.locks_dir.join(&candidate_name);
            if candidate_path.parent() != Some(self.locks_dir.as_path()) {
                return Err(CoreError::PathTraversalDenied(
                    "gpu lease temp path escaped locks directory".to_owned(),
                ));
            }
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate_path)
            {
                Ok(file) => return Ok((candidate_path, file)),
                Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                    last_err = Some(err);
                }
                Err(err) => return Err(io_storage_error("create gpu lease temp file", err)),
            }
        }
        let reason = last_err.map_or_else(|| "exhausted attempts".to_owned(), |e| e.to_string());
        Err(CoreError::StorageFailure(format!(
            "failed to create unique gpu lease temp file: {reason}"
        )))
    }

    fn rename_lock_to_stale_and_remove(&self, lock_path: &Path) -> Result<bool, CoreError> {
        let mut last_err: Option<std::io::Error> = None;
        for attempt in 0..MAX_FS_CONTENTION_ATTEMPTS {
            let stale_path = self.unique_sibling_path(lock_path, "stale")?;
            match std::fs::rename(lock_path, &stale_path) {
                Ok(()) => {
                    remove_file_if_exists(&stale_path)?;
                    return Ok(true);
                }
                Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
                Err(err) if is_transient_fs_contention(&err) => {
                    last_err = Some(err);
                    if attempt + 1 < MAX_FS_CONTENTION_ATTEMPTS {
                        std::thread::sleep(FS_CONTENTION_RETRY_DELAY);
                    }
                }
                Err(err) => return Err(io_storage_error("move gpu lease lock to stale", err)),
            }
        }
        match last_err {
            Some(err) => Err(io_storage_error("move gpu lease lock to stale", err)),
            None => Ok(false),
        }
    }

    fn try_reclaim_stale_lock_locked<F>(
        &self,
        lock_path: &Path,
        now_ms: i64,
        terminal_check: &F,
    ) -> Result<bool, CoreError>
    where
        F: Fn(&ExperimentId) -> bool,
    {
        match classify_lock_file(lock_path, now_ms, terminal_check)? {
            LockFileState::Missing => Ok(true),
            LockFileState::Active(_) | LockFileState::FreshUnreadable => Ok(false),
            LockFileState::Reclaimable => {
                let _ = self.rename_lock_to_stale_and_remove(lock_path)?;
                Ok(true)
            }
        }
    }

    fn try_reclaim_stale_lock<F>(
        &self,
        lock_path: &Path,
        now_ms: i64,
        terminal_check: &F,
    ) -> Result<bool, CoreError>
    where
        F: Fn(&ExperimentId) -> bool,
    {
        let Some(_guard) = self.try_acquire_reclaim_guard(lock_path)? else {
            return Ok(false);
        };
        self.try_reclaim_stale_lock_locked(lock_path, now_ms, terminal_check)
    }

    fn try_acquire_device<F>(
        &self,
        device: &GpuDevice,
        exp_id: &ExperimentId,
        pid: u32,
        now_ms: i64,
        terminal_check: &F,
    ) -> Result<Option<GpuLeaseView>, CoreError>
    where
        F: Fn(&ExperimentId) -> bool,
    {
        let lock_path = self.lock_path_for_uuid(&device.uuid)?;
        let _ = self.ensure_locks_dir()?;
        let record = GpuLeaseRecord {
            exp_id: exp_id.clone(),
            gpu_uuid: device.uuid.clone(),
            gpu_index: device.index,
            pid,
            acquired_at_ms: now_ms,
            lease_expires_at_ms: lease_expiry_ms(now_ms),
        };
        let payload = serialize_lease_record(&record)?;

        if write_new_lock_file(&lock_path, &payload)? {
            return Ok(Some(record.to_view()));
        }

        match classify_lock_file(&lock_path, now_ms, terminal_check)? {
            LockFileState::Missing => {
                if write_new_lock_file(&lock_path, &payload)? {
                    return Ok(Some(record.to_view()));
                }
                Ok(None)
            }
            LockFileState::Active(_) | LockFileState::FreshUnreadable => Ok(None),
            LockFileState::Reclaimable => {
                let Some(_guard) = self.try_acquire_reclaim_guard(&lock_path)? else {
                    return Ok(None);
                };
                if self.try_reclaim_stale_lock_locked(&lock_path, now_ms, terminal_check)?
                    && write_new_lock_file(&lock_path, &payload)?
                {
                    return Ok(Some(record.to_view()));
                }
                Ok(None)
            }
        }
    }

    pub fn acquire_for_policy<F>(
        &self,
        policy: &GpuPolicy,
        inventory: &GpuInventory,
        exp_id: &ExperimentId,
        pid: u32,
        now_ms: i64,
        terminal_check: F,
    ) -> Result<GpuLeaseAcquisition, CoreError>
    where
        F: Fn(&ExperimentId) -> bool,
    {
        policy.validate()?;
        if matches!(policy, GpuPolicy::None) {
            return Ok(GpuLeaseAcquisition::NotRequested);
        }
        if inventory.devices.is_empty() {
            if let GpuPolicy::Pin { index } = policy {
                return Err(CoreError::InvalidInput(format!(
                    "pinned GPU index {index} not found in empty inventory"
                )));
            }
            let reason = inventory
                .probe_error
                .clone()
                .unwrap_or_else(|| "no_gpus_detected".to_owned());
            return Ok(GpuLeaseAcquisition::DegradedNoGpu { reason });
        }

        match policy {
            GpuPolicy::None => Ok(GpuLeaseAcquisition::NotRequested),
            GpuPolicy::Auto => {
                let mut candidates: Vec<&GpuDevice> = inventory.devices.iter().collect();
                sort_ranked_devices(&mut candidates);
                for device in candidates {
                    if let Some(lease) =
                        self.try_acquire_device(device, exp_id, pid, now_ms, &terminal_check)?
                    {
                        return Ok(GpuLeaseAcquisition::Acquired(lease));
                    }
                }
                Ok(GpuLeaseAcquisition::Busy)
            }
            GpuPolicy::MinVramMb { mb } => {
                let max_total_mb = inventory
                    .devices
                    .iter()
                    .map(|device| device.vram_total_mb)
                    .max()
                    .unwrap_or(0);
                if max_total_mb < *mb {
                    return Ok(GpuLeaseAcquisition::InsufficientVram {
                        required_mb: *mb,
                        max_total_mb,
                    });
                }
                let mut candidates: Vec<&GpuDevice> = inventory
                    .devices
                    .iter()
                    .filter(|device| device.vram_free_mb >= *mb)
                    .collect();
                sort_ranked_devices(&mut candidates);
                for device in candidates {
                    if let Some(lease) =
                        self.try_acquire_device(device, exp_id, pid, now_ms, &terminal_check)?
                    {
                        return Ok(GpuLeaseAcquisition::Acquired(lease));
                    }
                }
                Ok(GpuLeaseAcquisition::Busy)
            }
            GpuPolicy::Pin { index } => {
                let Some(device) = inventory
                    .devices
                    .iter()
                    .find(|device| device.index == *index)
                else {
                    return Err(CoreError::InvalidInput(format!(
                        "pinned GPU index {index} not found in inventory"
                    )));
                };
                match self.try_acquire_device(device, exp_id, pid, now_ms, &terminal_check)? {
                    Some(lease) => Ok(GpuLeaseAcquisition::Acquired(lease)),
                    None => Ok(GpuLeaseAcquisition::Busy),
                }
            }
        }
    }

    pub fn refresh_heartbeat(
        &self,
        lease: &GpuLeaseView,
        now_ms: i64,
    ) -> Result<GpuLeaseView, CoreError> {
        let lock_path = self.lock_path_for_uuid(&lease.gpu_uuid)?;
        if self.verify_existing_locks_dir()?.is_none() {
            return Err(CoreError::NotFound(format!(
                "gpu lease lock not found for {}",
                lease.gpu_uuid
            )));
        }
        if read_bounded_lock_file(&lock_path)?.is_none() {
            return Err(CoreError::NotFound(format!(
                "gpu lease lock not found for {}",
                lease.gpu_uuid
            )));
        }
        let Some(_guard) = self.acquire_reclaim_guard_with_retry(&lock_path)? else {
            return Err(CoreError::ResourceBusy(format!(
                "gpu lease lock for {} is busy",
                lease.gpu_uuid
            )));
        };
        let Some(read) = read_bounded_lock_file(&lock_path)? else {
            return Err(CoreError::NotFound(format!(
                "gpu lease lock not found for {}",
                lease.gpu_uuid
            )));
        };
        let Some(existing) = parse_valid_lease_record(&read.bytes) else {
            return Err(CoreError::InvalidStateTransition {
                from: "corrupted_lease".to_owned(),
                to: "refreshed_lease".to_owned(),
                reason: format!("gpu lease lock for {} is corrupted", lease.gpu_uuid),
            });
        };
        if existing.exp_id != lease.exp_id || existing.gpu_uuid != lease.gpu_uuid {
            return Err(CoreError::InvalidStateTransition {
                from: format!("leased_by:{}", existing.exp_id),
                to: format!("heartbeat:{}", lease.exp_id),
                reason: format!(
                    "gpu lease for {} is owned by {}, not {}",
                    lease.gpu_uuid, existing.exp_id, lease.exp_id
                ),
            });
        }
        let updated = GpuLeaseRecord {
            exp_id: existing.exp_id,
            gpu_uuid: existing.gpu_uuid,
            gpu_index: existing.gpu_index,
            pid: lease.pid.unwrap_or(existing.pid),
            acquired_at_ms: existing.acquired_at_ms,
            lease_expires_at_ms: lease_expiry_ms(now_ms),
        };
        let payload = serialize_lease_record(&updated)?;
        let (tmp_path, mut tmp_file) = self.create_unique_temp_file(&lock_path)?;
        if let Err(err) = tmp_file.write_all(&payload).and_then(|()| tmp_file.flush()) {
            drop(tmp_file);
            let _ = remove_file_if_exists(&tmp_path);
            return Err(io_storage_error("write gpu lease heartbeat temp file", err));
        }
        drop(tmp_file);
        rename_replacing_lock(&tmp_path, &lock_path)?;
        Ok(updated.to_view())
    }

    pub fn release(&self, exp_id: &ExperimentId, gpu_uuid: &str) -> Result<bool, CoreError> {
        let lock_path = self.lock_path_for_uuid(gpu_uuid)?;
        if self.verify_existing_locks_dir()?.is_none() {
            return Ok(false);
        }
        if read_bounded_lock_file(&lock_path)?.is_none() {
            return Ok(false);
        }
        let Some(_guard) = self.acquire_reclaim_guard_with_retry(&lock_path)? else {
            return Err(CoreError::ResourceBusy(format!(
                "gpu lease lock for {gpu_uuid} is busy"
            )));
        };
        let Some(read) = read_bounded_lock_file(&lock_path)? else {
            return Ok(false);
        };
        let Some(existing) = parse_valid_lease_record(&read.bytes) else {
            return Ok(false);
        };
        if existing.exp_id != *exp_id || existing.gpu_uuid != gpu_uuid {
            return Ok(false);
        }
        self.rename_lock_to_stale_and_remove(&lock_path)
    }

    pub fn list_active_leases<F>(
        &self,
        now_ms: i64,
        terminal_check: F,
    ) -> Result<Vec<GpuLeaseView>, CoreError>
    where
        F: Fn(&ExperimentId) -> bool,
    {
        if self.verify_existing_locks_dir()?.is_none() {
            return Ok(Vec::new());
        }
        let read_dir = match std::fs::read_dir(&self.locks_dir) {
            Ok(read_dir) => read_dir,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => return Err(io_storage_error("read gpu locks directory", err)),
        };
        let mut active = Vec::new();
        for entry_result in read_dir {
            let entry =
                entry_result.map_err(|err| io_storage_error("iterate gpu locks directory", err))?;
            let Ok(file_name) = entry.file_name().into_string() else {
                continue;
            };
            if !is_valid_lock_filename(&file_name) {
                continue;
            }
            let path = entry.path();
            if path.parent() != Some(self.locks_dir.as_path()) {
                continue;
            }
            let metadata = match std::fs::symlink_metadata(&path) {
                Ok(metadata) => metadata,
                Err(err) if err.kind() == ErrorKind::NotFound => continue,
                Err(err) => return Err(io_storage_error("stat gpu lease lock file", err)),
            };
            let file_type = metadata.file_type();
            if is_link_path(&path, file_type) || !file_type.is_file() {
                continue;
            }
            match classify_lock_file(&path, now_ms, &terminal_check)? {
                LockFileState::Missing | LockFileState::FreshUnreadable => {}
                LockFileState::Active(record) => {
                    active.push(record.to_view());
                }
                LockFileState::Reclaimable => {
                    let _ = self.try_reclaim_stale_lock(&path, now_ms, &terminal_check)?;
                }
            }
        }
        active.sort_by(|left, right| {
            left.gpu_index
                .cmp(&right.gpu_index)
                .then_with(|| left.gpu_uuid.cmp(&right.gpu_uuid))
                .then_with(|| left.exp_id.cmp(&right.exp_id))
        });
        Ok(active)
    }
}
