use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsStr;
use std::fs::File;
use std::future::Future;
use std::io::{ErrorKind, Read};
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use siftrun_core::{
    AUDIT_SUMMARY_SCHEMA_VERSION, AuditFinding, AuditRequest, AuditSeverity, AuditSummary,
    AuditVerdict, CoreError, PaperAuditor, truncate_utf8_bytes,
};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::task::JoinHandle;

pub const MANUSIFT_AUDITOR_ID: &str = "manusift";
pub const MANUSIFT_WORKER_ENTRY_MODULE: &str = "manusift_runtime.worker_entry";
pub const MANUSIFT_REPO_AUDIT_CMD: &str = "repo-audit";
pub const MANUSIFT_AUDITOR_PROTOCOL_VERSION: &str = "v0.4-worker-entry";
pub const MAX_MANUSIFT_OUTPUT_BYTES: usize = 1_048_576;

pub const DEGRADED_BINARY_NOT_FOUND: &str = "binary_not_found";
pub const DEGRADED_MODULE_NOT_INSTALLED: &str = "module_not_installed";
pub const DEGRADED_AUDIT_TIMEOUT: &str = "audit_timeout";
pub const DEGRADED_INVALID_JSON: &str = "invalid_audit_json";
pub const DEGRADED_TERMINATED_BY_SIGNAL: &str = "terminated_by_signal";

const STDERR_DRAIN_GRACE_MS: u64 = 1_000;
const STREAM_CHUNK_BYTES: usize = 8_192;
const MAX_WORKER_ERROR_BYTES: usize = 120;
const MAX_CONSOLIDATED_IMPORTS_SUMMARY_BYTES: usize = 180;
const MAX_PORTABILITY_FINDINGS_PER_KIND: usize = 3;
const MAX_PORTABILITY_ROLLUP_SUMMARY_BYTES: usize = 160;
const MAX_PORTABILITY_ROLLUP_SAMPLE_LOCATIONS: usize = 3;
const MAX_INDIVIDUAL_NOTEBOOK_HAZARDS: usize = 3;
const MAX_DETAILED_NOTEBOOK_HAZARDS_WHEN_ROLLED_UP: usize = 1;
const MAX_NOTEBOOK_ROLLUP_SUMMARY_BYTES: usize = 140;
const MAX_NOTEBOOK_ROLLUP_SAMPLE_PATHS: usize = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManuSiftAdapterConfig {
    pub executable: PathBuf,
    pub prefix_args: Vec<String>,
    pub temp_dir: Option<PathBuf>,
}

impl Default for ManuSiftAdapterConfig {
    fn default() -> Self {
        let executable = if cfg!(windows) {
            PathBuf::from("python")
        } else {
            PathBuf::from("python3")
        };
        Self {
            executable,
            prefix_args: vec!["-m".to_owned(), MANUSIFT_WORKER_ENTRY_MODULE.to_owned()],
            temp_dir: None,
        }
    }
}

impl ManuSiftAdapterConfig {
    pub fn new(executable: impl Into<PathBuf>, prefix_args: Vec<String>) -> Self {
        Self {
            executable: executable.into(),
            prefix_args,
            temp_dir: None,
        }
    }

    pub fn for_python(executable: impl Into<PathBuf>) -> Self {
        Self {
            executable: executable.into(),
            prefix_args: vec!["-m".to_owned(), MANUSIFT_WORKER_ENTRY_MODULE.to_owned()],
            temp_dir: None,
        }
    }

    pub fn with_executable(mut self, executable: impl Into<PathBuf>) -> Self {
        self.executable = executable.into();
        self
    }

    pub fn with_prefix_args(mut self, prefix_args: Vec<String>) -> Self {
        self.prefix_args = prefix_args;
        self
    }

    pub fn with_temp_dir(mut self, temp_dir: PathBuf) -> Self {
        self.temp_dir = Some(temp_dir);
        self
    }
}

#[derive(Debug)]
pub struct ManuSiftAdapter {
    config: ManuSiftAdapterConfig,
    invocation_seq: AtomicU64,
}

impl Default for ManuSiftAdapter {
    fn default() -> Self {
        Self::new(ManuSiftAdapterConfig::default())
    }
}

impl ManuSiftAdapter {
    pub fn new(config: ManuSiftAdapterConfig) -> Self {
        Self {
            config,
            invocation_seq: AtomicU64::new(1),
        }
    }

    pub fn config(&self) -> &ManuSiftAdapterConfig {
        &self.config
    }

    fn resolve_executable_path(&self) -> Option<PathBuf> {
        let path_env = std::env::var_os("PATH");
        let pathext_env = std::env::var_os("PATHEXT");
        resolve_binary_in_env(
            &self.config.executable,
            path_env.as_deref(),
            pathext_env.as_deref(),
        )
    }

    fn create_temp_dir(&self) -> Result<(TempAuditDirGuard, u64), std::io::Error> {
        let base_dir = self
            .config
            .temp_dir
            .clone()
            .unwrap_or_else(std::env::temp_dir);
        let seq = self.invocation_seq.fetch_add(1, Ordering::Relaxed);
        let epoch_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir_name = format!(
            "siftrun_manusift_{}_{epoch_nanos}_{seq}",
            std::process::id()
        );
        let guard = TempAuditDirGuard::create(base_dir.join(dir_name))?;
        Ok((guard, seq))
    }

    async fn audit_inner(&self, request: &AuditRequest) -> AuditSummary {
        let started = Instant::now();
        if self.config.executable.as_os_str().is_empty() {
            return AuditSummary::unavailable(
                MANUSIFT_AUDITOR_ID,
                DEGRADED_BINARY_NOT_FOUND,
                elapsed_ms(started),
            );
        }

        let (temp_guard, seq) = match self.create_temp_dir() {
            Ok(pair) => pair,
            Err(err) => {
                return AuditSummary::unavailable(
                    MANUSIFT_AUDITOR_ID,
                    format!("temp_io_error:{}", err.kind()),
                    elapsed_ms(started),
                );
            }
        };

        let repo_path = resolve_repo_path(request);
        let req_payload = WorkerEntryRequest {
            job_id: format!("siftrun-audit-{}-{seq}", std::process::id()),
            cmd: MANUSIFT_REPO_AUDIT_CMD,
            params: RepoAuditParams {
                repo_path: repo_path.to_string_lossy().into_owned(),
            },
            cas_root: temp_guard.cas_root().to_string_lossy().into_owned(),
        };
        let req_bytes = match serde_json::to_vec(&req_payload) {
            Ok(bytes) => bytes,
            Err(_) => {
                return AuditSummary::unavailable(
                    MANUSIFT_AUDITOR_ID,
                    DEGRADED_INVALID_JSON,
                    elapsed_ms(started),
                );
            }
        };
        if let Err(err) = std::fs::write(temp_guard.request_path(), req_bytes) {
            return AuditSummary::unavailable(
                MANUSIFT_AUDITOR_ID,
                format!("temp_io_error:{}", err.kind()),
                elapsed_ms(started),
            );
        }

        let program = self
            .resolve_executable_path()
            .unwrap_or_else(|| self.config.executable.clone());

        let mut command = tokio::process::Command::new(&program);
        command
            .args(&self.config.prefix_args)
            .arg("--request")
            .arg(temp_guard.request_path())
            .arg("--response")
            .arg(temp_guard.response_path())
            .arg("--event-port")
            .arg("0")
            .current_dir(&request.workspace_root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(err) if err.kind() == ErrorKind::NotFound => {
                return AuditSummary::unavailable(
                    MANUSIFT_AUDITOR_ID,
                    DEGRADED_BINARY_NOT_FOUND,
                    elapsed_ms(started),
                );
            }
            Err(err) => {
                return AuditSummary::unavailable(
                    MANUSIFT_AUDITOR_ID,
                    format!("spawn_error:{}", err.kind()),
                    elapsed_ms(started),
                );
            }
        };

        let mut stdout_guard = AbortOnDrop::new(
            child
                .stdout
                .take()
                .map(|pipe| tokio::spawn(drain_stream(pipe))),
        );
        let mut stderr_guard = AbortOnDrop::new(
            child
                .stderr
                .take()
                .map(|pipe| tokio::spawn(read_bounded_stream(pipe, MAX_MANUSIFT_OUTPUT_BYTES))),
        );

        let timeout_duration = Duration::from_millis(request.timeout_ms.max(1));
        let status = match tokio::time::timeout(timeout_duration, child.wait()).await {
            Ok(Ok(status)) => status,
            Ok(Err(err)) => {
                stdout_guard.abort();
                stderr_guard.abort();
                return AuditSummary::unavailable(
                    MANUSIFT_AUDITOR_ID,
                    format!("wait_error:{}", err.kind()),
                    elapsed_ms(started),
                );
            }
            Err(_) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                stdout_guard.abort();
                stderr_guard.abort();
                return AuditSummary::unavailable(
                    MANUSIFT_AUDITOR_ID,
                    DEGRADED_AUDIT_TIMEOUT,
                    elapsed_ms(started),
                );
            }
        };

        stdout_guard.abort();
        let stderr_capture = collect_stderr(stderr_guard.take()).await;
        let duration_ms = elapsed_ms(started);

        if !status.success() {
            let Some(code) = status.code() else {
                return AuditSummary::unavailable(
                    MANUSIFT_AUDITOR_ID,
                    DEGRADED_TERMINATED_BY_SIGNAL,
                    duration_ms,
                );
            };
            if is_module_not_installed_stderr(&stderr_capture.bytes) {
                return AuditSummary::unavailable(
                    MANUSIFT_AUDITOR_ID,
                    DEGRADED_MODULE_NOT_INSTALLED,
                    duration_ms,
                );
            }
            if let ResponseFileRead::Content(bytes) =
                read_bounded_file(temp_guard.response_path(), MAX_MANUSIFT_OUTPUT_BYTES)
                && let Ok(summary) = parse_worker_entry_response(&bytes, duration_ms)
                && summary.verdict == AuditVerdict::Unavailable
            {
                return summary;
            }
            return AuditSummary::unavailable(
                MANUSIFT_AUDITOR_ID,
                format!("exit_code:{code}"),
                duration_ms,
            );
        }

        match read_bounded_file(temp_guard.response_path(), MAX_MANUSIFT_OUTPUT_BYTES) {
            ResponseFileRead::Content(bytes) => {
                match parse_worker_entry_response(&bytes, duration_ms) {
                    Ok(summary) => summary,
                    Err(()) => AuditSummary::unavailable(
                        MANUSIFT_AUDITOR_ID,
                        DEGRADED_INVALID_JSON,
                        duration_ms,
                    ),
                }
            }
            ResponseFileRead::AbsentOrEmpty
            | ResponseFileRead::TooLarge
            | ResponseFileRead::IoError => {
                AuditSummary::unavailable(MANUSIFT_AUDITOR_ID, DEGRADED_INVALID_JSON, duration_ms)
            }
        }
    }
}

impl PaperAuditor for ManuSiftAdapter {
    fn auditor_id(&self) -> &'static str {
        MANUSIFT_AUDITOR_ID
    }

    fn is_available(&self) -> bool {
        self.resolve_executable_path().is_some()
    }

    fn audit<'a>(
        &'a self,
        request: &'a AuditRequest,
    ) -> Pin<Box<dyn Future<Output = Result<AuditSummary, CoreError>> + Send + 'a>> {
        Box::pin(async move { Ok(self.audit_inner(request).await) })
    }
}

struct TempAuditDirGuard {
    root: PathBuf,
    request_path: PathBuf,
    response_path: PathBuf,
    cas_root: PathBuf,
}

impl TempAuditDirGuard {
    fn create(root: PathBuf) -> Result<Self, std::io::Error> {
        let cas_root = root.join("cas");
        std::fs::create_dir_all(&cas_root)?;
        let request_path = root.join("request.json");
        let response_path = root.join("response.json");
        Ok(Self {
            root,
            request_path,
            response_path,
            cas_root,
        })
    }

    fn request_path(&self) -> &Path {
        &self.request_path
    }

    fn response_path(&self) -> &Path {
        &self.response_path
    }

    fn cas_root(&self) -> &Path {
        &self.cas_root
    }
}

impl Drop for TempAuditDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

struct AbortOnDrop<T> {
    handle: Option<JoinHandle<T>>,
}

impl<T> AbortOnDrop<T> {
    fn new(handle: Option<JoinHandle<T>>) -> Self {
        Self { handle }
    }

    fn take(&mut self) -> Option<JoinHandle<T>> {
        self.handle.take()
    }

    fn abort(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.abort();
    }
}

struct BoundedCapture {
    bytes: Vec<u8>,
}

impl BoundedCapture {
    fn empty() -> Self {
        Self { bytes: Vec::new() }
    }
}

enum ResponseFileRead {
    AbsentOrEmpty,
    Content(Vec<u8>),
    TooLarge,
    IoError,
}

#[derive(serde::Serialize)]
struct WorkerEntryRequest {
    job_id: String,
    cmd: &'static str,
    params: RepoAuditParams,
    cas_root: String,
}

#[derive(serde::Serialize)]
struct RepoAuditParams {
    repo_path: String,
}

#[derive(serde::Deserialize)]
struct RawWorkerEntryResponse {
    ok: bool,
    #[serde(default)]
    error: Option<serde_json::Value>,
    #[serde(default)]
    result: Option<serde_json::Value>,
}

#[derive(serde::Deserialize)]
struct RawRepoAuditResult {
    #[serde(default)]
    escalations: Option<Vec<RawEscalation>>,
    #[serde(default)]
    portability_hazards: Option<Vec<RawPortabilityHazard>>,
    #[serde(default)]
    undeclared_imports: Option<Vec<String>>,
    #[serde(default)]
    notebook_audit: Option<Vec<RawNotebookAudit>>,
    #[serde(default)]
    risk_flags: Option<Vec<String>>,
}

#[derive(serde::Deserialize)]
struct RawEscalation {
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    blocking: bool,
    #[serde(default)]
    gate: Option<String>,
    #[serde(default)]
    question: Option<String>,
    #[serde(default)]
    remediation: Option<String>,
}

#[derive(serde::Deserialize)]
struct RawPortabilityHazard {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    line: Option<u64>,
    #[serde(default)]
    detail: Option<String>,
    #[serde(default)]
    raw: Option<String>,
}

#[derive(serde::Deserialize)]
struct RawNotebookAudit {
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    has_hazards: bool,
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn resolve_repo_path(request: &AuditRequest) -> PathBuf {
    for raw_target in &request.target_paths {
        let candidate = if raw_target.is_absolute() {
            raw_target.clone()
        } else {
            request.workspace_root.join(raw_target)
        };
        if let Ok(meta) = std::fs::metadata(&candidate) {
            if meta.is_dir() {
                return candidate;
            }
            if meta.is_file()
                && let Some(parent) = candidate.parent()
                && !parent.as_os_str().is_empty()
            {
                return parent.to_path_buf();
            }
        }
    }
    request.workspace_root.clone()
}

fn non_empty_trimmed(value: Option<String>) -> Option<String> {
    value.and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    })
}

fn format_worker_error(error: Option<&serde_json::Value>) -> String {
    let raw = match error {
        Some(serde_json::Value::String(text)) => text.clone(),
        Some(serde_json::Value::Null) | None => "unknown".to_owned(),
        Some(other) => other.to_string(),
    };
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let base = if collapsed.is_empty() {
        "unknown"
    } else {
        collapsed.as_str()
    };
    let short = truncate_utf8_bytes(base, MAX_WORKER_ERROR_BYTES);
    format!("worker_entry_error:{short}")
}

fn is_module_not_installed_stderr(bytes: &[u8]) -> bool {
    let lower = String::from_utf8_lossy(bytes).to_ascii_lowercase();
    lower.contains("no module named") && lower.contains("manusift_runtime")
}

async fn read_bounded_stream<R: AsyncRead + Unpin>(
    mut reader: R,
    limit: usize,
) -> std::io::Result<BoundedCapture> {
    let mut bytes = Vec::new();
    let mut buf = [0u8; STREAM_CHUNK_BYTES];
    loop {
        let n = reader.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        let remaining = limit.saturating_sub(bytes.len());
        if remaining > 0 {
            let take = n.min(remaining);
            bytes.extend_from_slice(&buf[..take]);
        }
    }
    Ok(BoundedCapture { bytes })
}

async fn drain_stream<R: AsyncRead + Unpin>(mut reader: R) {
    let mut buf = [0u8; STREAM_CHUNK_BYTES];
    while let Ok(n) = reader.read(&mut buf).await {
        if n == 0 {
            break;
        }
    }
}

async fn collect_stderr(
    handle: Option<JoinHandle<std::io::Result<BoundedCapture>>>,
) -> BoundedCapture {
    let Some(handle) = handle else {
        return BoundedCapture::empty();
    };
    let abort_handle = handle.abort_handle();
    match tokio::time::timeout(Duration::from_millis(STDERR_DRAIN_GRACE_MS), handle).await {
        Ok(Ok(Ok(capture))) => capture,
        Ok(Ok(Err(_))) | Ok(Err(_)) => BoundedCapture::empty(),
        Err(_) => {
            abort_handle.abort();
            BoundedCapture::empty()
        }
    }
}

fn read_bounded_file(path: &Path, limit: usize) -> ResponseFileRead {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return ResponseFileRead::AbsentOrEmpty,
        Err(_) => return ResponseFileRead::IoError,
    };
    let max_read = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut bytes = Vec::new();
    if file.take(max_read).read_to_end(&mut bytes).is_err() {
        return ResponseFileRead::IoError;
    }
    if bytes.len() > limit {
        return ResponseFileRead::TooLarge;
    }
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return ResponseFileRead::AbsentOrEmpty;
    }
    ResponseFileRead::Content(bytes)
}

fn flag_variants(raw: &str) -> Vec<String> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return Vec::new();
    }
    let mut variants = Vec::with_capacity(4);
    variants.push(lower.clone());
    if let Some(stem) = lower.strip_suffix("ies")
        && !stem.is_empty()
    {
        variants.push(format!("{stem}y"));
    } else if let Some(stem) = lower.strip_suffix('y')
        && !stem.is_empty()
    {
        variants.push(format!("{stem}ies"));
    }
    if let Some(stem) = lower.strip_suffix('s')
        && !stem.is_empty()
    {
        variants.push(stem.to_owned());
    } else {
        variants.push(format!("{lower}s"));
    }
    variants
}

fn record_covered_flag(covered: &mut HashSet<String>, raw: &str) {
    for variant in flag_variants(raw) {
        covered.insert(variant);
    }
}

fn mark_flag_if_uncovered(covered: &mut HashSet<String>, raw: &str) -> bool {
    let variants = flag_variants(raw);
    if variants.is_empty() || variants.iter().any(|v| covered.contains(v)) {
        return false;
    }
    for variant in variants {
        covered.insert(variant);
    }
    true
}

const fn severity_rank(severity: AuditSeverity) -> u8 {
    match severity {
        AuditSeverity::Critical => 0,
        AuditSeverity::Warning => 1,
        AuditSeverity::Info => 2,
    }
}

fn dedup_sorted_undeclared_imports(raw_imports: Vec<String>) -> Vec<String> {
    let mut by_lower: BTreeMap<String, String> = BTreeMap::new();
    for pkg in raw_imports {
        let trimmed = pkg.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        match by_lower.get_mut(&lower) {
            Some(existing) => {
                if trimmed == lower && *existing != lower {
                    *existing = trimmed.to_owned();
                }
            }
            None => {
                by_lower.insert(lower, trimmed.to_owned());
            }
        }
    }
    by_lower.into_values().collect()
}

fn format_consolidated_undeclared_imports(pkgs: &[String]) -> String {
    let total = pkgs.len();
    let prefix = format!("undeclared imports ({total}): ");
    let full_joined = pkgs.join(", ");
    if prefix.len().saturating_add(full_joined.len()) <= MAX_CONSOLIDATED_IMPORTS_SUMMARY_BYTES {
        return format!("{prefix}{full_joined}");
    }

    let mut included = 0usize;
    let mut body = String::new();
    for (idx, pkg) in pkgs.iter().enumerate() {
        let next_included = idx + 1;
        let remaining_after = total.saturating_sub(next_included);
        let suffix = if remaining_after > 0 {
            format!(", +{remaining_after} more")
        } else {
            String::new()
        };
        let sep = if idx == 0 { "" } else { ", " };
        let candidate_len = prefix
            .len()
            .saturating_add(body.len())
            .saturating_add(sep.len())
            .saturating_add(pkg.len())
            .saturating_add(suffix.len());
        if candidate_len <= MAX_CONSOLIDATED_IMPORTS_SUMMARY_BYTES {
            body.push_str(sep);
            body.push_str(pkg);
            included = next_included;
        } else {
            break;
        }
    }

    if included > 0 {
        let remaining = total.saturating_sub(included);
        return format!("{prefix}{body}, +{remaining} more");
    }

    let remaining = total.saturating_sub(1);
    let suffix = format!(", +{remaining} more");
    let available = MAX_CONSOLIDATED_IMPORTS_SUMMARY_BYTES
        .saturating_sub(prefix.len().saturating_add(suffix.len()));
    if let Some(first_pkg) = pkgs.first()
        && available > 0
    {
        let clipped = truncate_utf8_bytes(first_pkg, available);
        if !clipped.is_empty() {
            return format!("{prefix}{clipped}{suffix}");
        }
    }

    let fallback = format!("{prefix}+{total} more");
    truncate_utf8_bytes(&fallback, MAX_CONSOLIDATED_IMPORTS_SUMMARY_BYTES).to_owned()
}

struct PortabilityHazardEntry {
    location: Option<String>,
    summary: String,
}

struct PortabilityKindGroup {
    kind: String,
    entries: Vec<PortabilityHazardEntry>,
    seen: HashSet<(Option<String>, String)>,
}

fn format_portability_rollup(kind: &str, overflow_locations: &[&str], remaining: usize) -> String {
    let noun = if remaining == 1 {
        "occurrence"
    } else {
        "occurrences"
    };
    let base = format!("+{remaining} more {kind} {noun}");
    if base.len() >= MAX_PORTABILITY_ROLLUP_SUMMARY_BYTES {
        return truncate_utf8_bytes(&base, MAX_PORTABILITY_ROLLUP_SUMMARY_BYTES);
    }

    let mut unique_locs: Vec<&str> = Vec::new();
    let mut seen_locs: HashSet<&str> = HashSet::new();
    for &loc in overflow_locations {
        let trimmed = loc.trim();
        if !trimmed.is_empty() && seen_locs.insert(trimmed) {
            unique_locs.push(trimmed);
        }
    }
    if unique_locs.is_empty() {
        return base;
    }

    let open = " (e.g. ";
    let mut body = String::new();
    let mut included = 0usize;
    for (idx, &loc) in unique_locs
        .iter()
        .take(MAX_PORTABILITY_ROLLUP_SAMPLE_LOCATIONS)
        .enumerate()
    {
        let next_included = idx + 1;
        let has_more_after = next_included < unique_locs.len() || remaining > next_included;
        let close = if has_more_after { ", ...)" } else { ")" };
        let sep = if idx == 0 { "" } else { ", " };
        let candidate_len = base
            .len()
            .saturating_add(open.len())
            .saturating_add(body.len())
            .saturating_add(sep.len())
            .saturating_add(loc.len())
            .saturating_add(close.len());
        if candidate_len <= MAX_PORTABILITY_ROLLUP_SUMMARY_BYTES {
            body.push_str(sep);
            body.push_str(loc);
            included = next_included;
        } else {
            break;
        }
    }

    if included > 0 {
        let has_more = included < unique_locs.len() || remaining > included;
        let close = if has_more { ", ...)" } else { ")" };
        return format!("{base}{open}{body}{close}");
    }

    let close = if unique_locs.len() > 1 || remaining > 1 {
        ", ...)"
    } else {
        "...)"
    };
    let available = MAX_PORTABILITY_ROLLUP_SUMMARY_BYTES.saturating_sub(
        base.len()
            .saturating_add(open.len())
            .saturating_add(close.len()),
    );
    if let Some(&first_loc) = unique_locs.first()
        && available >= 8
    {
        let clipped = truncate_utf8_bytes(first_loc, available);
        if !clipped.is_empty() {
            return format!("{base}{open}{clipped}{close}");
        }
    }

    base
}

fn format_notebook_hazard_rollup(overflow_paths: &[&str], extra: usize) -> String {
    let noun = if extra == 1 { "notebook" } else { "notebooks" };
    let base = format!("{extra} additional {noun} with state hazards");
    if base.len() >= MAX_NOTEBOOK_ROLLUP_SUMMARY_BYTES {
        return truncate_utf8_bytes(&base, MAX_NOTEBOOK_ROLLUP_SUMMARY_BYTES);
    }

    let mut unique_paths: Vec<&str> = Vec::new();
    let mut seen_paths: HashSet<&str> = HashSet::new();
    for &path in overflow_paths {
        let trimmed = path.trim();
        if !trimmed.is_empty() && seen_paths.insert(trimmed) {
            unique_paths.push(trimmed);
        }
    }
    if unique_paths.is_empty() {
        return base;
    }

    let open = " (";
    let mut body = String::new();
    let mut included = 0usize;
    for (idx, &path) in unique_paths
        .iter()
        .take(MAX_NOTEBOOK_ROLLUP_SAMPLE_PATHS)
        .enumerate()
    {
        let next_included = idx + 1;
        let has_more_after = next_included < unique_paths.len() || extra > next_included;
        let close = if has_more_after { ", ...)" } else { ")" };
        let sep = if idx == 0 { "" } else { ", " };
        let candidate_len = base
            .len()
            .saturating_add(open.len())
            .saturating_add(body.len())
            .saturating_add(sep.len())
            .saturating_add(path.len())
            .saturating_add(close.len());
        if candidate_len <= MAX_NOTEBOOK_ROLLUP_SUMMARY_BYTES {
            body.push_str(sep);
            body.push_str(path);
            included = next_included;
        } else {
            break;
        }
    }

    if included > 0 {
        let has_more = included < unique_paths.len() || extra > included;
        let close = if has_more { ", ...)" } else { ")" };
        return format!("{base}{open}{body}{close}");
    }

    let close = if unique_paths.len() > 1 || extra > 1 {
        ", ...)"
    } else {
        "...)"
    };
    let available = MAX_NOTEBOOK_ROLLUP_SUMMARY_BYTES.saturating_sub(
        base.len()
            .saturating_add(open.len())
            .saturating_add(close.len()),
    );
    if let Some(&first_path) = unique_paths.first()
        && available >= 8
    {
        let clipped = truncate_utf8_bytes(first_path, available);
        if !clipped.is_empty() {
            return format!("{base}{open}{clipped}{close}");
        }
    }

    base
}

fn notebook_hazard_finding(file: Option<String>) -> AuditFinding {
    let summary = match file.as_deref() {
        Some(path) => format!("notebook hazard in {path}"),
        None => "notebook state hazard detected".to_owned(),
    };
    AuditFinding {
        rule_id: "notebook.state_hazard".to_owned(),
        severity: AuditSeverity::Warning,
        location: file,
        summary,
    }
}

fn deduplicate_findings(findings: Vec<AuditFinding>) -> Vec<AuditFinding> {
    let mut deduped: Vec<AuditFinding> = Vec::with_capacity(findings.len());
    let mut seen: HashMap<(String, Option<String>, String), usize> =
        HashMap::with_capacity(findings.len());
    for finding in findings {
        let key = (
            finding.rule_id.clone(),
            finding.location.clone(),
            finding.summary.clone(),
        );
        if let Some(&existing_idx) = seen.get(&key) {
            if let Some(existing) = deduped.get_mut(existing_idx)
                && severity_rank(finding.severity) < severity_rank(existing.severity)
            {
                existing.severity = finding.severity;
            }
        } else {
            seen.insert(key, deduped.len());
            deduped.push(finding);
        }
    }
    deduped
}

fn parse_worker_entry_response(bytes: &[u8], duration_ms: u64) -> Result<AuditSummary, ()> {
    let text = std::str::from_utf8(bytes).map_err(|_| ())?.trim();
    if text.is_empty() {
        return Err(());
    }
    let envelope: RawWorkerEntryResponse = serde_json::from_str(text).map_err(|_| ())?;
    if !envelope.ok {
        return Ok(AuditSummary::unavailable(
            MANUSIFT_AUDITOR_ID,
            format_worker_error(envelope.error.as_ref()),
            duration_ms,
        ));
    }

    let result_val = envelope.result.ok_or(())?;
    if !result_val.is_object() {
        return Err(());
    }
    let audit_result: RawRepoAuditResult = serde_json::from_value(result_val).map_err(|_| ())?;

    let mut findings = Vec::new();
    let mut covered_flags = HashSet::new();

    for esc in audit_result.escalations.unwrap_or_default() {
        let rule_id = non_empty_trimmed(esc.code).unwrap_or_else(|| "escalation".to_owned());
        record_covered_flag(&mut covered_flags, &rule_id);
        let severity = if esc.blocking {
            AuditSeverity::Critical
        } else {
            AuditSeverity::Warning
        };
        let location = non_empty_trimmed(esc.gate);
        let summary = non_empty_trimmed(esc.question)
            .or_else(|| non_empty_trimmed(esc.remediation))
            .unwrap_or_else(|| format!("audit escalation: {rule_id}"));
        findings.push(AuditFinding {
            rule_id,
            severity,
            location,
            summary,
        });
    }

    let portability_hazards = audit_result.portability_hazards.unwrap_or_default();
    if !portability_hazards.is_empty() {
        record_covered_flag(&mut covered_flags, "portability_hazard");
    }
    let mut portability_groups: Vec<PortabilityKindGroup> = Vec::new();
    let mut portability_kind_index: HashMap<String, usize> = HashMap::new();
    for hazard in portability_hazards {
        let kind = non_empty_trimmed(hazard.kind).unwrap_or_else(|| "unknown".to_owned());
        record_covered_flag(&mut covered_flags, &kind);
        let rule_id = format!("portability.{kind}");
        record_covered_flag(&mut covered_flags, &rule_id);
        let location = non_empty_trimmed(hazard.file).map(|file| match hazard.line {
            Some(line) if line > 0 => format!("{file}:{line}"),
            _ => file,
        });
        let summary = non_empty_trimmed(hazard.detail)
            .or_else(|| non_empty_trimmed(hazard.raw))
            .unwrap_or_else(|| kind.clone());
        let group_idx = match portability_kind_index.get(&kind) {
            Some(&idx) => idx,
            None => {
                let idx = portability_groups.len();
                portability_kind_index.insert(kind.clone(), idx);
                portability_groups.push(PortabilityKindGroup {
                    kind,
                    entries: Vec::new(),
                    seen: HashSet::new(),
                });
                idx
            }
        };
        let group = &mut portability_groups[group_idx];
        if group.seen.insert((location.clone(), summary.clone())) {
            group
                .entries
                .push(PortabilityHazardEntry { location, summary });
        }
    }
    for group in portability_groups {
        let rule_id = format!("portability.{}", group.kind);
        let total_entries = group.entries.len();
        let detailed_count = total_entries.min(MAX_PORTABILITY_FINDINGS_PER_KIND);
        for entry in &group.entries[..detailed_count] {
            findings.push(AuditFinding {
                rule_id: rule_id.clone(),
                severity: AuditSeverity::Warning,
                location: entry.location.clone(),
                summary: entry.summary.clone(),
            });
        }
        if total_entries > MAX_PORTABILITY_FINDINGS_PER_KIND {
            let remaining = total_entries - MAX_PORTABILITY_FINDINGS_PER_KIND;
            let overflow_locations: Vec<&str> = group.entries[MAX_PORTABILITY_FINDINGS_PER_KIND..]
                .iter()
                .filter_map(|entry| entry.location.as_deref())
                .collect();
            findings.push(AuditFinding {
                rule_id,
                severity: AuditSeverity::Warning,
                location: None,
                summary: format_portability_rollup(&group.kind, &overflow_locations, remaining),
            });
        }
    }

    let unique_pkgs =
        dedup_sorted_undeclared_imports(audit_result.undeclared_imports.unwrap_or_default());
    match unique_pkgs.as_slice() {
        [] => {}
        [single] => {
            record_covered_flag(&mut covered_flags, "undeclared_import");
            findings.push(AuditFinding {
                rule_id: "dependency.undeclared_import".to_owned(),
                severity: AuditSeverity::Warning,
                location: None,
                summary: format!("undeclared import: {single}"),
            });
        }
        many => {
            record_covered_flag(&mut covered_flags, "undeclared_import");
            findings.push(AuditFinding {
                rule_id: "dependency.undeclared_import".to_owned(),
                severity: AuditSeverity::Warning,
                location: None,
                summary: format_consolidated_undeclared_imports(many),
            });
        }
    }

    let mut named_dirty_notebooks: BTreeSet<String> = BTreeSet::new();
    let mut has_unnamed_dirty_notebook = false;
    for nb in audit_result.notebook_audit.unwrap_or_default() {
        if !nb.has_hazards {
            continue;
        }
        match non_empty_trimmed(nb.file) {
            Some(path) => {
                named_dirty_notebooks.insert(path);
            }
            None => {
                has_unnamed_dirty_notebook = true;
            }
        }
    }
    let mut dirty_notebooks: Vec<Option<String>> =
        named_dirty_notebooks.into_iter().map(Some).collect();
    if has_unnamed_dirty_notebook {
        dirty_notebooks.push(None);
    }
    if !dirty_notebooks.is_empty() {
        record_covered_flag(&mut covered_flags, "notebook_hazard");
        record_covered_flag(&mut covered_flags, "notebook_state_hazard");
    }
    if dirty_notebooks.len() <= MAX_INDIVIDUAL_NOTEBOOK_HAZARDS {
        for file in dirty_notebooks {
            findings.push(notebook_hazard_finding(file));
        }
    } else {
        let detailed_count =
            MAX_DETAILED_NOTEBOOK_HAZARDS_WHEN_ROLLED_UP.min(dirty_notebooks.len());
        for file in &dirty_notebooks[..detailed_count] {
            findings.push(notebook_hazard_finding(file.clone()));
        }
        let extra = dirty_notebooks.len() - detailed_count;
        let overflow_paths: Vec<&str> = dirty_notebooks[detailed_count..]
            .iter()
            .filter_map(|path| path.as_deref())
            .collect();
        findings.push(AuditFinding {
            rule_id: "notebook.state_hazard".to_owned(),
            severity: AuditSeverity::Warning,
            location: None,
            summary: format_notebook_hazard_rollup(&overflow_paths, extra),
        });
    }

    for raw_flag in audit_result.risk_flags.unwrap_or_default() {
        let flag = raw_flag.trim();
        if flag.is_empty() {
            continue;
        }
        if !mark_flag_if_uncovered(&mut covered_flags, flag) {
            continue;
        }
        let lower = flag.to_ascii_lowercase();
        let severity = match lower.as_str() {
            "no_lockfile" | "missing_dependency_manifest" => AuditSeverity::Info,
            _ => AuditSeverity::Warning,
        };
        findings.push(AuditFinding {
            rule_id: format!("risk_flag.{flag}"),
            severity,
            location: None,
            summary: format!("repository risk flag: {flag}"),
        });
    }

    let mut findings = deduplicate_findings(findings);
    findings.sort_by_key(|finding| severity_rank(finding.severity));

    let verdict = if findings
        .iter()
        .any(|item| item.severity == AuditSeverity::Critical)
    {
        AuditVerdict::Fail
    } else if findings
        .iter()
        .any(|item| item.severity == AuditSeverity::Warning)
    {
        AuditVerdict::Warn
    } else {
        AuditVerdict::Pass
    };

    let findings_total = u32::try_from(findings.len()).unwrap_or(u32::MAX);
    let mut summary = AuditSummary {
        schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
        auditor_id: MANUSIFT_AUDITOR_ID.to_owned(),
        auditor_version: Some(MANUSIFT_AUDITOR_PROTOCOL_VERSION.to_owned()),
        verdict,
        findings_total,
        findings,
        degraded_reason: None,
        duration_ms,
    };
    summary.clamp_findings();
    Ok(summary)
}

fn is_bare_command_name(path: &Path) -> bool {
    let mut components = path.components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

fn resolve_binary_in_env(
    binary_path: &Path,
    path_env: Option<&OsStr>,
    pathext_env: Option<&OsStr>,
) -> Option<PathBuf> {
    if binary_path.as_os_str().is_empty() {
        return None;
    }
    if !is_bare_command_name(binary_path) {
        return match_executable_candidate(binary_path, pathext_env);
    }
    let path_var = path_env?;
    for dir in std::env::split_paths(path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(binary_path);
        if let Some(found) = match_executable_candidate(&candidate, pathext_env) {
            return Some(found);
        }
    }
    None
}

#[cfg(windows)]
fn match_executable_candidate(candidate: &Path, pathext_env: Option<&OsStr>) -> Option<PathBuf> {
    if is_executable_file(candidate) {
        return Some(candidate.to_path_buf());
    }
    if candidate.extension().is_none() {
        for ext in windows_pathext_entries(pathext_env) {
            let mut full = candidate.as_os_str().to_os_string();
            full.push(&ext);
            let with_ext = PathBuf::from(full);
            if is_executable_file(&with_ext) {
                return Some(with_ext);
            }
        }
    }
    None
}

#[cfg(not(windows))]
fn match_executable_candidate(candidate: &Path, _pathext_env: Option<&OsStr>) -> Option<PathBuf> {
    if is_executable_file(candidate) {
        Some(candidate.to_path_buf())
    } else {
        None
    }
}

#[cfg(windows)]
fn windows_pathext_entries(pathext_env: Option<&OsStr>) -> Vec<String> {
    let raw = pathext_env
        .and_then(OsStr::to_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(".EXE;.CMD;.BAT;.COM");
    let mut entries = Vec::new();
    for part in raw.split(';') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('.') {
            entries.push(trimmed.to_owned());
        } else {
            entries.push(format!(".{trimmed}"));
        }
    }
    if entries.is_empty() {
        entries.extend(
            [".EXE", ".CMD", ".BAT", ".COM"]
                .into_iter()
                .map(str::to_owned),
        );
    }
    entries
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    std::fs::metadata(path)
        .is_ok_and(|meta| meta.is_file() && (meta.permissions().mode() & 0o111 != 0))
}

#[cfg(not(unix))]
fn is_executable_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.is_file())
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::ffi::OsString;

    use siftrun_core::MAX_AUDIT_FINDINGS_INLINE;

    use super::*;

    #[test]
    fn default_config_targets_worker_entry_module() {
        let cfg = ManuSiftAdapterConfig::default();
        #[cfg(windows)]
        assert_eq!(cfg.executable, PathBuf::from("python"));
        #[cfg(not(windows))]
        assert_eq!(cfg.executable, PathBuf::from("python3"));
        assert_eq!(
            cfg.prefix_args,
            vec!["-m".to_owned(), MANUSIFT_WORKER_ENTRY_MODULE.to_owned()]
        );
        assert!(cfg.temp_dir.is_none());
    }

    #[test]
    fn parse_worker_entry_response_maps_all_repo_audit_sections_and_verdicts()
    -> Result<(), Box<dyn Error>> {
        let pass_payload = br#"{"ok":true,"result":{"risk_flags":["no_lockfile","missing_dependency_manifest","no_lockfile"]}}"#;
        let pass_summary = parse_worker_entry_response(pass_payload, 12)
            .map_err(|()| "expected valid pass response")?;
        assert_eq!(pass_summary.schema_version, AUDIT_SUMMARY_SCHEMA_VERSION);
        assert_eq!(pass_summary.auditor_id, MANUSIFT_AUDITOR_ID);
        assert_eq!(
            pass_summary.auditor_version.as_deref(),
            Some(MANUSIFT_AUDITOR_PROTOCOL_VERSION)
        );
        assert_eq!(pass_summary.verdict, AuditVerdict::Pass);
        assert_eq!(pass_summary.findings_total, 2);
        assert_eq!(pass_summary.findings.len(), 2);
        assert!(
            pass_summary
                .findings
                .iter()
                .all(|f| f.severity == AuditSeverity::Info)
        );

        let warn_payload = br#"{
            "ok": true,
            "result": {
                "escalations": [
                    {"code": "GATE_WARN", "blocking": false, "gate": "repro", "question": "Confirm seed"}
                ],
                "portability_hazards": [
                    {"kind": "absolute_path", "file": "train.py", "line": 42, "detail": "hardcoded /data path"},
                    {"kind": "os_specific", "file": "run.sh", "line": 0, "raw": "bashism"}
                ],
                "undeclared_imports": ["scipy"],
                "notebook_audit": [
                    {"file": "clean.ipynb", "has_hazards": false},
                    {"file": "dirty.ipynb", "has_hazards": true}
                ],
                "risk_flags": ["no_lockfile", "custom_risk", "undeclared_imports"]
            }
        }"#;
        let warn_summary = parse_worker_entry_response(warn_payload, 25)
            .map_err(|()| "expected valid warn response")?;
        assert_eq!(warn_summary.verdict, AuditVerdict::Warn);
        assert_eq!(warn_summary.findings_total, 7);
        assert!(
            warn_summary
                .findings
                .iter()
                .any(|f| f.rule_id == "portability.absolute_path"
                    && f.location.as_deref() == Some("train.py:42"))
        );
        assert!(warn_summary.findings.iter().any(|f| {
            f.rule_id == "portability.os_specific"
                && f.location.as_deref() == Some("run.sh")
                && f.summary == "bashism"
        }));
        assert!(warn_summary.findings.iter().any(|f| {
            f.rule_id == "dependency.undeclared_import" && f.summary == "undeclared import: scipy"
        }));
        assert!(warn_summary.findings.iter().any(|f| {
            f.rule_id == "notebook.state_hazard"
                && f.location.as_deref() == Some("dirty.ipynb")
                && f.summary == "notebook hazard in dirty.ipynb"
        }));
        assert!(
            warn_summary
                .findings
                .iter()
                .any(|f| f.rule_id == "risk_flag.custom_risk"
                    && f.severity == AuditSeverity::Warning)
        );
        assert!(
            !warn_summary
                .findings
                .iter()
                .any(|f| f.rule_id == "risk_flag.undeclared_imports")
        );

        let mut hazards = Vec::new();
        for idx in 0..20u32 {
            hazards.push(format!(
                r#"{{"kind":"abs_path_{idx}","file":"src/f{idx}.py","line":{idx},"detail":"hazard {idx}"}}"#
            ));
        }
        let fail_payload = format!(
            r#"{{"ok":true,"result":{{"escalations":[{{"code":"BLOCK_01","blocking":true,"gate":"integrity","remediation":"fix leakage"}}],"portability_hazards":[{}]}}}}"#,
            hazards.join(",")
        );
        let fail_summary = parse_worker_entry_response(fail_payload.as_bytes(), 40)
            .map_err(|()| "expected valid fail response")?;
        assert_eq!(fail_summary.verdict, AuditVerdict::Fail);
        assert_eq!(fail_summary.findings_total, 21);
        assert_eq!(fail_summary.findings.len(), MAX_AUDIT_FINDINGS_INLINE);
        assert_eq!(fail_summary.findings[0].severity, AuditSeverity::Critical);
        assert_eq!(fail_summary.findings[0].rule_id, "BLOCK_01");
        assert_eq!(fail_summary.findings[0].summary, "fix leakage");
        Ok(())
    }

    #[test]
    fn parse_worker_entry_response_handles_ok_false_and_rejects_malformed_json()
    -> Result<(), Box<dyn Error>> {
        let long_err = "e".repeat(250);
        let err_payload = format!(r#"{{"ok":false,"error":"{long_err}"}}"#);
        let err_summary = parse_worker_entry_response(err_payload.as_bytes(), 9)
            .map_err(|()| "expected ok:false to map to unavailable")?;
        assert_eq!(err_summary.verdict, AuditVerdict::Unavailable);
        let reason = err_summary
            .degraded_reason
            .ok_or("expected degraded_reason")?;
        assert!(reason.starts_with("worker_entry_error:"));
        let msg_part = reason
            .strip_prefix("worker_entry_error:")
            .ok_or("missing prefix")?;
        assert!(msg_part.len() <= MAX_WORKER_ERROR_BYTES);

        assert!(parse_worker_entry_response(b"", 1).is_err());
        assert!(parse_worker_entry_response(b"{}", 1).is_err());
        assert!(parse_worker_entry_response(br#"{"ok":true}"#, 1).is_err());
        assert!(parse_worker_entry_response(br#"{"ok":true,"result":[]}"#, 1).is_err());
        assert!(
            parse_worker_entry_response(br#"{"ok":true,"result":{"escalations":"bad"}}"#, 1)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn detects_module_not_installed_from_python_stderr() {
        assert!(is_module_not_installed_stderr(
            b"python: No module named manusift_runtime\n"
        ));
        assert!(is_module_not_installed_stderr(
            b"ModuleNotFoundError: No module named 'manusift_runtime.worker_entry'\n"
        ));
        assert!(!is_module_not_installed_stderr(
            b"ModuleNotFoundError: No module named 'numpy'\n"
        ));
        assert!(!is_module_not_installed_stderr(b"traceback: runtime error"));
    }

    #[test]
    fn resolve_binary_in_env_searches_path_entries() -> Result<(), Box<dyn Error>> {
        let dir = std::env::temp_dir().join(format!(
            "siftrun_manusift_path_probe_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;

        #[cfg(windows)]
        let bin_file = dir.join("fake_tool_probe.cmd");
        #[cfg(not(windows))]
        let bin_file = dir.join("fake_tool_probe");

        std::fs::write(&bin_file, b"@echo off\n")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&bin_file)?.permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&bin_file, perms)?;
        }

        let joined_path = std::env::join_paths([&dir])?;
        let pathext = OsString::from(".EXE;.CMD;.BAT");
        let resolved = resolve_binary_in_env(
            Path::new("fake_tool_probe"),
            Some(joined_path.as_os_str()),
            Some(pathext.as_os_str()),
        )
        .ok_or("expected fake_tool_probe to resolve in PATH")?;
        assert_eq!(
            std::fs::canonicalize(&resolved)?,
            std::fs::canonicalize(&bin_file)?
        );

        let missing = resolve_binary_in_env(
            Path::new("definitely_not_present_bin_xyz"),
            Some(joined_path.as_os_str()),
            Some(pathext.as_os_str()),
        );
        assert!(missing.is_none());

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn consolidated_undeclared_imports_and_finding_dedup_handle_edge_cases()
    -> Result<(), Box<dyn Error>> {
        let small = vec!["alpha".to_owned(), "beta".to_owned(), "gamma".to_owned()];
        assert_eq!(
            format_consolidated_undeclared_imports(&small),
            "undeclared imports (3): alpha, beta, gamma"
        );

        let utf8_huge = vec!["包".repeat(80), "依赖".repeat(60)];
        let utf8_summary = format_consolidated_undeclared_imports(&utf8_huge);
        assert!(utf8_summary.len() <= MAX_CONSOLIDATED_IMPORTS_SUMMARY_BYTES);
        assert!(utf8_summary.starts_with("undeclared imports (2): "));
        assert!(utf8_summary.ends_with(", +1 more"));

        let dup_severity_payload = br#"{
            "ok": true,
            "result": {
                "escalations": [
                    {"code": "SAME_CODE", "blocking": false, "gate": "integrity", "question": "duplicate gate"},
                    {"code": "SAME_CODE", "blocking": true, "gate": "integrity", "question": "duplicate gate"}
                ]
            }
        }"#;
        let summary = parse_worker_entry_response(dup_severity_payload, 5)
            .map_err(|()| "expected valid escalated dedup response")?;
        assert_eq!(summary.verdict, AuditVerdict::Fail);
        assert_eq!(summary.findings_total, 1);
        assert_eq!(summary.findings.len(), 1);
        assert_eq!(summary.findings[0].severity, AuditSeverity::Critical);

        let no_loc = format_portability_rollup("hardcoded_path", &[], 5);
        assert_eq!(no_loc, "+5 more hardcoded_path occurrences");
        assert!(no_loc.len() <= MAX_PORTABILITY_ROLLUP_SUMMARY_BYTES);

        let one_occ = format_portability_rollup("hardcoded_path", &["mod_01.py:2"], 1);
        assert_eq!(
            one_occ,
            "+1 more hardcoded_path occurrence (e.g. mod_01.py:2)"
        );

        let utf8_loc = format!("路径/{}.py:12", "模块".repeat(45));
        let utf8_rollup =
            format_portability_rollup("hardcoded_path", &[utf8_loc.as_str(), "mod_02.py:1"], 12);
        assert!(utf8_rollup.len() <= MAX_PORTABILITY_ROLLUP_SUMMARY_BYTES);
        assert!(utf8_rollup.starts_with("+12 more hardcoded_path occurrences"));

        let nb_no_paths = format_notebook_hazard_rollup(&[], 4);
        assert_eq!(nb_no_paths, "4 additional notebooks with state hazards");
        assert!(nb_no_paths.len() <= MAX_NOTEBOOK_ROLLUP_SUMMARY_BYTES);

        let nb_utf8_path = format!("笔记本/{}.ipynb", "实验".repeat(40));
        let nb_utf8_rollup =
            format_notebook_hazard_rollup(&[nb_utf8_path.as_str(), "nb_02.ipynb"], 11);
        assert!(nb_utf8_rollup.len() <= MAX_NOTEBOOK_ROLLUP_SUMMARY_BYTES);
        assert!(nb_utf8_rollup.starts_with("11 additional notebooks with state hazards"));
        Ok(())
    }
}
