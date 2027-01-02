use std::collections::HashSet;
use std::fs::File;
use std::future::Future;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::time::Duration;

use siftrun_core::{
    BoundedJson, ClaimVerdict, Clock, CoreError, ExperimentStore, GuardGoal, MAX_ID_LEN,
    MAX_PAPER_ARCHIVE_BYTES, MAX_PAPER_CHUNK_EXCERPT_BYTES, MAX_PAPER_CLAIMS_PER_DOC,
    MAX_PAPER_INPUT_DEPTH, MAX_PAPER_SECTION_BYTES, MAX_TIMEOUT_SECS, MetricQuery, MetricRecord,
    PaperChunkKind, PaperChunkRecord, PaperClaimRecord, PaperClaimStatus, PaperDocRecord,
    PaperSearchHit, PaperSectionView, PaperSourceKind, PaperSpecData, PaperSpecInput,
    PaperSpecMode, PaperTableView, RequestId, ResponseEnvelope, Sha256, WorkspaceId, sha256_hex,
    truncate_utf8_bytes, validate_arxiv_id, validate_relative_path,
};
use tokio::io::{AsyncRead, AsyncReadExt};

use crate::paper_parser::{
    PaperParseLimits, ParsedClaimGoal, ParsedPaper, expand_latex_inputs, parse_latex_paper,
    strip_latex_comments,
};

pub const MAX_PAPER_ARCHIVE_ENTRIES: usize = 2_048;
pub const MAX_PAPER_EXTRACTED_BYTES: u64 = 2 * (MAX_PAPER_ARCHIVE_BYTES as u64);
pub const DEFAULT_ARXIV_FETCH_TIMEOUT_SECS: u64 = 120;
pub const DEFAULT_TAR_TIMEOUT_SECS: u64 = 60;
pub const DEFAULT_PAPER_QUERY_LIMIT: usize = 64;
pub const DEFAULT_PAPER_SEARCH_LIMIT: usize = 16;

const TOOL_PAPER_SPEC: &str = "paper_spec";
const DRAIN_SCRATCH_BYTES: usize = 4_096;
const FILE_HASH_BUF_BYTES: usize = 8_192;
const MAX_TAR_LIST_OUTPUT_BYTES: usize = 2 * 1024 * 1024;
const MAX_SUBPROCESS_STDERR_BYTES: usize = 16_384;
const MAX_SUBPROCESS_STDOUT_BYTES: usize = 16_384;
const MAX_SECTION_SCAN_LIMIT: usize = 2_048;
const CLAIM_METRIC_SCAN_LIMIT: u32 = 4_096;
const SECTION_INDEX_EXCERPT_BYTES: usize = 160;
const MAX_PAPER_TITLE_BYTES: usize = 256;
const MAX_TEX_SNIFF_BYTES: usize = 256 * 1024;
const DOC_HASH_PREFIX_LEN: usize = 12;
const PIPE_DRAIN_GRACE: Duration = Duration::from_secs(2);
const PIPE_TIMEOUT_GRACE: Duration = Duration::from_millis(250);

#[cfg(windows)]
const WINDOWS_CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
const WINDOWS_MAX_PATH_UTF16: usize = 260;

pub type PaperFetchFuture<'a> = Pin<Box<dyn Future<Output = Result<(), CoreError>> + Send + 'a>>;

pub trait PaperFetcher: Send + Sync {
    fn fetch_arxiv_source<'a>(
        &'a self,
        arxiv_id: &'a str,
        dest_part_path: &'a Path,
        timeout: Duration,
        max_bytes: usize,
    ) -> PaperFetchFuture<'a>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemCurlPaperFetcher {
    curl_bin: String,
}

impl Default for SystemCurlPaperFetcher {
    fn default() -> Self {
        Self {
            curl_bin: "curl".to_owned(),
        }
    }
}

impl SystemCurlPaperFetcher {
    pub fn with_binary(curl_bin: impl Into<String>) -> Self {
        Self {
            curl_bin: curl_bin.into(),
        }
    }
}

fn build_arxiv_curl_args(
    arxiv_id: &str,
    dest_part_path: &Path,
    timeout: Duration,
    max_bytes: usize,
) -> Result<Vec<String>, CoreError> {
    let validated = validate_arxiv_id(arxiv_id)?;
    let clamped_timeout = clamp_subprocess_timeout(timeout, DEFAULT_ARXIV_FETCH_TIMEOUT_SECS);
    let max_time_secs = clamped_timeout.as_secs().max(1);
    let capped_bytes = max_bytes.clamp(1, MAX_PAPER_ARCHIVE_BYTES);
    let dest_arg = format_clean_path(dest_part_path);
    let url = format!("https://arxiv.org/e-print/{validated}");
    Ok(vec![
        "--fail".to_owned(),
        "--location".to_owned(),
        "--globoff".to_owned(),
        "--proto".to_owned(),
        "=https".to_owned(),
        "--proto-redir".to_owned(),
        "=https".to_owned(),
        "--silent".to_owned(),
        "--show-error".to_owned(),
        "--max-time".to_owned(),
        max_time_secs.to_string(),
        "--max-filesize".to_owned(),
        capped_bytes.to_string(),
        "-o".to_owned(),
        dest_arg,
        "--".to_owned(),
        url,
    ])
}

impl PaperFetcher for SystemCurlPaperFetcher {
    fn fetch_arxiv_source<'a>(
        &'a self,
        arxiv_id: &'a str,
        dest_part_path: &'a Path,
        timeout: Duration,
        max_bytes: usize,
    ) -> PaperFetchFuture<'a> {
        Box::pin(async move {
            let clamped_timeout =
                clamp_subprocess_timeout(timeout, DEFAULT_ARXIV_FETCH_TIMEOUT_SECS);
            let args = build_arxiv_curl_args(arxiv_id, dest_part_path, clamped_timeout, max_bytes)?;
            let outcome = run_bounded_subprocess(
                &self.curl_bin,
                &args,
                None,
                clamped_timeout,
                MAX_SUBPROCESS_STDOUT_BYTES,
                MAX_SUBPROCESS_STDERR_BYTES,
                "curl_not_found",
            )
            .await?;
            if !outcome.success {
                let stderr_msg = sanitize_short_stderr(&outcome.stderr, 256);
                let code_desc = outcome
                    .exit_code
                    .map_or_else(|| "signal".to_owned(), |code| code.to_string());
                return Err(CoreError::ExecutionFailure(format!(
                    "arxiv fetch failed with exit code {code_desc}: {stderr_msg}"
                )));
            }
            Ok(())
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaperServiceConfig {
    pub parse_limits: PaperParseLimits,
    pub tar_bin: String,
    pub tar_timeout: Duration,
    pub fetch_timeout: Duration,
}

impl Default for PaperServiceConfig {
    fn default() -> Self {
        Self {
            parse_limits: PaperParseLimits {
                max_depth: MAX_PAPER_INPUT_DEPTH,
                max_claims: MAX_PAPER_CLAIMS_PER_DOC,
                ..PaperParseLimits::default()
            },
            tar_bin: "tar".to_owned(),
            tar_timeout: Duration::from_secs(DEFAULT_TAR_TIMEOUT_SECS),
            fetch_timeout: Duration::from_secs(DEFAULT_ARXIV_FETCH_TIMEOUT_SECS),
        }
    }
}

pub struct PaperServiceContext<'a> {
    pub store: &'a dyn ExperimentStore,
    pub clock: &'a dyn Clock,
    pub workspace_id: &'a WorkspaceId,
    pub workspace_root: &'a Path,
    pub fetcher: &'a dyn PaperFetcher,
    pub config: &'a PaperServiceConfig,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PaperImportSource {
    LocalTex(String),
    LocalTarGz(String),
    Arxiv(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaperImportRequest {
    pub doc_id: Option<String>,
    pub source: PaperImportSource,
    pub preferred_method: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArchiveCompression {
    Gzip,
    UncompressedTar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TarEntryKind {
    RegularFile,
    Directory,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TarListEntry {
    kind: TarEntryKind,
    size_bytes: u64,
    path: String,
}

struct BoundedReadOutput {
    bytes: Vec<u8>,
    truncated: bool,
}

struct SubprocessOutcome {
    success: bool,
    exit_code: Option<i32>,
    stdout: Vec<u8>,
    stdout_truncated: bool,
    stderr: Vec<u8>,
}

struct ExtractedPaperSource {
    source_kind: PaperSourceKind,
    source_ref: String,
    source_sha256: String,
    main_source_file: String,
    expanded_tex: String,
}

struct TexCandidate {
    rel_posix: String,
    byte_size: u64,
    abs_path: PathBuf,
    has_documentclass: bool,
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

fn clamp_subprocess_timeout(timeout: Duration, default_secs: u64) -> Duration {
    let fallback = Duration::from_secs(default_secs.clamp(1, MAX_TIMEOUT_SECS));
    if timeout.is_zero() {
        fallback
    } else {
        timeout.min(Duration::from_secs(MAX_TIMEOUT_SECS))
    }
}

fn compute_checked_deadline(
    timeout: Duration,
    default_secs: u64,
) -> (Duration, tokio::time::Instant) {
    let bounded = clamp_subprocess_timeout(timeout, default_secs);
    let now = tokio::time::Instant::now();
    let deadline = now.checked_add(bounded).unwrap_or(now);
    (bounded, deadline)
}

async fn read_bounded_and_drain_async<R: AsyncRead + Unpin>(
    mut pipe: R,
    limit: usize,
) -> std::io::Result<BoundedReadOutput> {
    let cap = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut captured = Vec::new();
    (&mut pipe).take(cap).read_to_end(&mut captured).await?;
    let truncated = captured.len() > limit;
    if truncated {
        captured.truncate(limit);
    }
    let mut scratch = [0u8; DRAIN_SCRATCH_BYTES];
    loop {
        match pipe.read(&mut scratch).await {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(BoundedReadOutput {
        bytes: captured,
        truncated,
    })
}

async fn collect_pipe_output(
    task: Option<tokio::task::JoinHandle<std::io::Result<BoundedReadOutput>>>,
    grace: Duration,
) -> BoundedReadOutput {
    let Some(mut handle) = task else {
        return BoundedReadOutput {
            bytes: Vec::new(),
            truncated: false,
        };
    };
    match tokio::time::timeout(grace, &mut handle).await {
        Ok(Ok(Ok(output))) => output,
        Ok(Ok(Err(_))) | Ok(Err(_)) => BoundedReadOutput {
            bytes: Vec::new(),
            truncated: false,
        },
        Err(_) => {
            handle.abort();
            let _ = handle.await;
            BoundedReadOutput {
                bytes: Vec::new(),
                truncated: false,
            }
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

async fn run_bounded_subprocess(
    program: &str,
    args: &[String],
    cwd: Option<&Path>,
    timeout: Duration,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
    not_found_code: &str,
) -> Result<SubprocessOutcome, CoreError> {
    if program.trim().is_empty() {
        return Err(CoreError::ExecutionFailure(format!(
            "unavailable: {not_found_code} (empty executable path)"
        )));
    }
    let (bounded_timeout, deadline) = compute_checked_deadline(timeout, DEFAULT_TAR_TIMEOUT_SECS);
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("LC_ALL", "C")
        .env("LANG", "C")
        .env("TZ", "UTC");
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(windows)]
    cmd.creation_flags(WINDOWS_CREATE_NO_WINDOW);

    let mut child = cmd.spawn().map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            CoreError::ExecutionFailure(format!("unavailable: {not_found_code} ({err})"))
        } else {
            CoreError::ExecutionFailure(format!("failed to spawn '{program}': {err}"))
        }
    })?;
    let os_pid = child.id();

    let stdout_task = child
        .stdout
        .take()
        .map(|pipe| tokio::spawn(read_bounded_and_drain_async(pipe, max_stdout_bytes)));
    let stderr_task = child
        .stderr
        .take()
        .map(|pipe| tokio::spawn(read_bounded_and_drain_async(pipe, max_stderr_bytes)));

    let wait_res = tokio::time::timeout_at(deadline, child.wait()).await;
    match wait_res {
        Ok(Ok(status)) => {
            let stdout_out = collect_pipe_output(stdout_task, PIPE_DRAIN_GRACE).await;
            let stderr_out = collect_pipe_output(stderr_task, PIPE_DRAIN_GRACE).await;
            Ok(SubprocessOutcome {
                success: status.success(),
                exit_code: status.code(),
                stdout: stdout_out.bytes,
                stdout_truncated: stdout_out.truncated,
                stderr: stderr_out.bytes,
            })
        }
        Ok(Err(err)) => {
            kill_and_reap_async_child(&mut child, os_pid).await;
            let _ = collect_pipe_output(stdout_task, PIPE_TIMEOUT_GRACE).await;
            let _ = collect_pipe_output(stderr_task, PIPE_TIMEOUT_GRACE).await;
            Err(CoreError::ExecutionFailure(format!(
                "subprocess '{program}' wait failed: {err}"
            )))
        }
        Err(_) => {
            kill_and_reap_async_child(&mut child, os_pid).await;
            let _ = collect_pipe_output(stdout_task, PIPE_TIMEOUT_GRACE).await;
            let _ = collect_pipe_output(stderr_task, PIPE_TIMEOUT_GRACE).await;
            Err(CoreError::ExecutionTimeout {
                timeout_secs: bounded_timeout.as_secs().max(1),
            })
        }
    }
}

fn sanitize_short_stderr(bytes: &[u8], max_bytes: usize) -> String {
    let raw = String::from_utf8_lossy(bytes);
    let mut cleaned = String::with_capacity(raw.len().min(max_bytes));
    let mut prev_ws = true;
    for ch in raw.chars() {
        if ch.is_control() || ch.is_whitespace() {
            if !prev_ws {
                cleaned.push(' ');
                prev_ws = true;
            }
        } else {
            cleaned.push(ch);
            prev_ws = false;
        }
    }
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        "no stderr output".to_owned()
    } else {
        truncate_utf8_bytes(trimmed, max_bytes)
    }
}

fn validate_doc_id(doc_id: &str) -> Result<(), CoreError> {
    if doc_id.is_empty() {
        return Err(CoreError::InvalidInput(
            "doc_id must not be empty".to_owned(),
        ));
    }
    if doc_id.len() > MAX_ID_LEN {
        return Err(CoreError::InvalidInput(format!(
            "doc_id length {} exceeds limit {MAX_ID_LEN}",
            doc_id.len()
        )));
    }
    if doc_id.contains("..") || doc_id.contains('/') || doc_id.contains('\\') {
        return Err(CoreError::PathTraversalDenied(
            "doc_id contains forbidden path sequence".to_owned(),
        ));
    }
    if doc_id.starts_with('.')
        || !doc_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
    {
        return Err(CoreError::InvalidInput(
            "doc_id must contain only ASCII alphanumeric, '-', '_', or '.'".to_owned(),
        ));
    }
    Ok(())
}

pub fn sanitize_arxiv_cache_id(raw: &str) -> String {
    if raw.is_empty() {
        return "_empty".to_owned();
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len() + 8);
    for (idx, &byte) in bytes.iter().enumerate() {
        let safe_literal = if byte == b'.' {
            idx > 0 && bytes.get(idx.saturating_sub(1)) != Some(&b'.')
        } else {
            byte.is_ascii_alphanumeric() || byte == b'-'
        };
        if safe_literal {
            out.push(char::from(byte));
        } else {
            out.push('_');
            out.push(hex_nibble_lower(byte >> 4));
            out.push(hex_nibble_lower(byte & 0x0f));
        }
    }
    out
}

const fn hex_nibble_lower(nibble: u8) -> char {
    match nibble {
        0..=9 => (b'0' + nibble) as char,
        _ => (b'a' + (nibble - 10)) as char,
    }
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

fn validate_strict_relative_source_path(raw: &str) -> Result<String, CoreError> {
    if raw.trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "source_path must not be empty".to_owned(),
        ));
    }
    if raw.chars().any(char::is_control) {
        return Err(CoreError::InvalidInput(
            "source_path must not contain control or NUL characters".to_owned(),
        ));
    }
    if raw.contains('\\') {
        return Err(CoreError::PathTraversalDenied(
            "source_path must not contain backslashes".to_owned(),
        ));
    }
    let normalized = validate_relative_path(raw)?;
    if normalized == "." {
        return Err(CoreError::InvalidInput(
            "source_path must refer to a file inside workspace".to_owned(),
        ));
    }
    Ok(normalized)
}

fn resolve_contained_file(
    canon_ws_root: &Path,
    raw_rel: &str,
) -> Result<(String, PathBuf), CoreError> {
    let normalized = validate_strict_relative_source_path(raw_rel)?;
    let segments: Vec<&str> = normalized
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .collect();
    if segments.is_empty() {
        return Err(CoreError::InvalidInput(
            "source_path must refer to a file inside workspace".to_owned(),
        ));
    }
    let mut current = canon_ws_root.to_path_buf();
    for (idx, segment) in segments.iter().enumerate() {
        current.push(segment);
        let meta = std::fs::symlink_metadata(&current).map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                CoreError::NotFound(format!("paper source file not found: {normalized}"))
            } else {
                CoreError::StorageFailure(format!(
                    "failed to inspect paper source path '{normalized}': {err}"
                ))
            }
        })?;
        if is_symlink_or_reparse(&meta) {
            return Err(CoreError::PathTraversalDenied(format!(
                "symlink or reparse point is not permitted in paper source path: {normalized}"
            )));
        }
        let is_last = idx + 1 == segments.len();
        if is_last {
            if !meta.file_type().is_file() {
                return Err(CoreError::InvalidInput(format!(
                    "paper source path is not a regular file: {normalized}"
                )));
            }
        } else if !meta.file_type().is_dir() {
            return Err(CoreError::NotFound(format!(
                "paper source parent is not a directory: {normalized}"
            )));
        }
    }
    let canon_target = current.canonicalize().map_err(|err| {
        CoreError::StorageFailure(format!(
            "failed to canonicalize paper source path '{normalized}': {err}"
        ))
    })?;
    if !canon_target.starts_with(canon_ws_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "paper source path escapes workspace_root: {normalized}"
        )));
    }
    Ok((normalized, canon_target))
}

fn verify_contained_existing_file(
    path: &Path,
    canon_ws_root: &Path,
    label: &str,
) -> Result<Option<(PathBuf, u64)>, CoreError> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(CoreError::StorageFailure(format!(
                "failed to inspect '{label}': {err}"
            )));
        }
    };
    if is_symlink_or_reparse(&meta) {
        return Err(CoreError::PathTraversalDenied(format!(
            "symlink or reparse point is not permitted at '{label}'"
        )));
    }
    if !meta.file_type().is_file() {
        return Err(CoreError::PathTraversalDenied(format!(
            "expected regular file at '{label}'"
        )));
    }
    let canon = path.canonicalize().map_err(|err| {
        CoreError::StorageFailure(format!("failed to canonicalize '{label}': {err}"))
    })?;
    if !canon.starts_with(canon_ws_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "path '{label}' escapes workspace_root"
        )));
    }
    Ok(Some((canon, meta.len())))
}

fn validate_single_dir_segment(segment: &str) -> Result<(), CoreError> {
    if segment.is_empty()
        || segment == "."
        || segment == ".."
        || segment.contains('/')
        || segment.contains('\\')
        || segment.contains(':')
        || segment.chars().any(char::is_control)
    {
        return Err(CoreError::PathTraversalDenied(format!(
            "illegal directory segment: {segment}"
        )));
    }
    Ok(())
}

fn ensure_contained_dir(canon_ws_root: &Path, segments: &[&str]) -> Result<PathBuf, CoreError> {
    let mut current = canon_ws_root.to_path_buf();
    for segment in segments {
        validate_single_dir_segment(segment)?;
        current.push(segment);
        match std::fs::symlink_metadata(&current) {
            Ok(meta) => {
                if is_symlink_or_reparse(&meta) {
                    return Err(CoreError::PathTraversalDenied(format!(
                        "symlink or reparse point is not permitted at '{}'",
                        segment
                    )));
                }
                if !meta.file_type().is_dir() {
                    return Err(CoreError::PathTraversalDenied(format!(
                        "expected directory at '{}'",
                        segment
                    )));
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {
                if let Err(create_err) = std::fs::create_dir(&current)
                    && create_err.kind() != ErrorKind::AlreadyExists
                {
                    return Err(CoreError::StorageFailure(format!(
                        "failed to create directory '{}': {create_err}",
                        segment
                    )));
                }
                let post_meta = std::fs::symlink_metadata(&current).map_err(|meta_err| {
                    CoreError::StorageFailure(format!(
                        "failed to verify created directory '{}': {meta_err}",
                        segment
                    ))
                })?;
                if is_symlink_or_reparse(&post_meta) || !post_meta.file_type().is_dir() {
                    return Err(CoreError::PathTraversalDenied(format!(
                        "created directory '{}' is not a real directory",
                        segment
                    )));
                }
            }
            Err(err) => {
                return Err(CoreError::StorageFailure(format!(
                    "failed to inspect directory '{}': {err}",
                    segment
                )));
            }
        }
        let canon_step = current.canonicalize().map_err(|err| {
            CoreError::StorageFailure(format!(
                "failed to canonicalize directory '{}': {err}",
                segment
            ))
        })?;
        if !canon_step.starts_with(canon_ws_root) {
            return Err(CoreError::PathTraversalDenied(format!(
                "directory '{}' escapes workspace_root",
                segment
            )));
        }
        current = canon_step;
    }
    Ok(current)
}

#[cfg(unix)]
fn make_writable_best_effort(path: &Path, is_dir: bool) {
    use std::os::unix::fs::PermissionsExt as _;

    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if is_symlink_or_reparse(&meta) {
            return;
        }
        let current_mode = meta.permissions().mode();
        let required_bits = if is_dir { 0o700 } else { 0o600 };
        if (current_mode & required_bits) != required_bits {
            let mut perms = meta.permissions();
            perms.set_mode(current_mode | required_bits);
            let _ = std::fs::set_permissions(path, perms);
        }
    }
}

#[cfg(windows)]
#[allow(clippy::permissions_set_readonly_false)]
fn make_writable_best_effort(path: &Path, _is_dir: bool) {
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if is_symlink_or_reparse(&meta) {
            return;
        }
        let mut perms = meta.permissions();
        if perms.readonly() {
            perms.set_readonly(false);
            let _ = std::fs::set_permissions(path, perms);
        }
    }
}

#[cfg(not(any(unix, windows)))]
fn make_writable_best_effort(_path: &Path, _is_dir: bool) {}

fn remove_dir_tree_no_follow(dir: &Path, canon_ws_root: &Path) -> Result<(), CoreError> {
    let root_meta = match std::fs::symlink_metadata(dir) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(err) => {
            return Err(CoreError::StorageFailure(format!(
                "failed to inspect directory before cleanup: {err}"
            )));
        }
    };
    if is_symlink_or_reparse(&root_meta) {
        return Err(CoreError::PathTraversalDenied(
            "refusing to clean up symlink or reparse point directory".to_owned(),
        ));
    }
    if !root_meta.file_type().is_dir() {
        return Err(CoreError::PathTraversalDenied(
            "extract target path is not a real directory".to_owned(),
        ));
    }
    let canon_dir = dir.canonicalize().map_err(|err| {
        CoreError::StorageFailure(format!("failed to canonicalize cleanup directory: {err}"))
    })?;
    if !canon_dir.starts_with(canon_ws_root) || canon_dir == canon_ws_root {
        return Err(CoreError::PathTraversalDenied(
            "cleanup directory escapes workspace_root".to_owned(),
        ));
    }

    make_writable_best_effort(&canon_dir, true);

    let mut visit_stack = vec![canon_dir.clone()];
    let mut dirs_to_remove = Vec::new();
    let mut visited = 0usize;
    while let Some(current_dir) = visit_stack.pop() {
        visited = visited.saturating_add(1);
        if visited > MAX_PAPER_ARCHIVE_ENTRIES.saturating_mul(4) {
            return Err(CoreError::StorageFailure(
                "extract cleanup exceeded directory safety limit".to_owned(),
            ));
        }
        make_writable_best_effort(&current_dir, true);
        let read_dir = std::fs::read_dir(&current_dir).map_err(|err| {
            CoreError::StorageFailure(format!("failed to read cleanup directory: {err}"))
        })?;
        for entry_res in read_dir {
            let entry = entry_res.map_err(|err| {
                CoreError::StorageFailure(format!("failed to iterate cleanup directory: {err}"))
            })?;
            let child_path = entry.path();
            let meta = std::fs::symlink_metadata(&child_path).map_err(|err| {
                CoreError::StorageFailure(format!("failed to inspect cleanup entry: {err}"))
            })?;
            if is_symlink_or_reparse(&meta) {
                return Err(CoreError::PathTraversalDenied(
                    "symlink or reparse point found inside extract directory during cleanup"
                        .to_owned(),
                ));
            }
            if meta.file_type().is_dir() {
                let canon_child = child_path.canonicalize().map_err(|err| {
                    CoreError::StorageFailure(format!(
                        "failed to canonicalize cleanup subdirectory: {err}"
                    ))
                })?;
                if !canon_child.starts_with(&canon_dir) {
                    return Err(CoreError::PathTraversalDenied(
                        "cleanup subdirectory escapes extract directory".to_owned(),
                    ));
                }
                make_writable_best_effort(&canon_child, true);
                visit_stack.push(canon_child);
            } else {
                make_writable_best_effort(&child_path, false);
                std::fs::remove_file(&child_path).map_err(|err| {
                    CoreError::StorageFailure(format!("failed to remove extracted file: {err}"))
                })?;
            }
        }
        dirs_to_remove.push(current_dir);
    }
    for dir_path in dirs_to_remove.into_iter().rev() {
        make_writable_best_effort(&dir_path, true);
        std::fs::remove_dir(&dir_path).map_err(|err| {
            CoreError::StorageFailure(format!("failed to remove extracted directory: {err}"))
        })?;
    }
    Ok(())
}

fn prepare_clean_extract_dir(canon_ws_root: &Path, doc_id: &str) -> Result<PathBuf, CoreError> {
    let doc_dir = ensure_contained_dir(canon_ws_root, &[".siftrun", "papers", doc_id])?;
    let src_dir = doc_dir.join("src");
    remove_dir_tree_no_follow(&src_dir, canon_ws_root)?;
    ensure_contained_dir(canon_ws_root, &[".siftrun", "papers", doc_id, "src"])
}

fn hash_and_sniff_file_bounded(
    path: &Path,
    max_bytes: usize,
) -> Result<(String, u64, Vec<u8>), CoreError> {
    let mut file = File::open(path).map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            CoreError::NotFound(format!("paper file not found: {err}"))
        } else {
            CoreError::StorageFailure(format!("failed to open paper file: {err}"))
        }
    })?;
    let meta = file.metadata().map_err(|err| {
        CoreError::StorageFailure(format!("failed to read paper file metadata: {err}"))
    })?;
    if !meta.file_type().is_file() {
        return Err(CoreError::InvalidInput(
            "paper file is not a regular file".to_owned(),
        ));
    }
    let max_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if meta.len() > max_u64 {
        return Err(CoreError::InvalidInput(format!(
            "paper file size {} exceeds limit {max_bytes}",
            meta.len()
        )));
    }
    let mut hasher = Sha256::new();
    let mut buf = [0u8; FILE_HASH_BUF_BYTES];
    let mut total_read = 0u64;
    let mut header = Vec::with_capacity(512);
    loop {
        let n = file.read(&mut buf).map_err(|err| {
            CoreError::StorageFailure(format!("failed to read paper file: {err}"))
        })?;
        if n == 0 {
            break;
        }
        total_read = total_read.saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
        if total_read > max_u64 {
            return Err(CoreError::InvalidInput(format!(
                "paper file size exceeds limit {max_bytes}"
            )));
        }
        if header.len() < 512 {
            let take_len = (512 - header.len()).min(n);
            header.extend_from_slice(&buf[..take_len]);
        }
        hasher.update(&buf[..n]);
    }
    Ok((hasher.finalize_hex(), total_read, header))
}

fn detect_archive_compression(header: &[u8]) -> Option<ArchiveCompression> {
    if header.len() >= 2 && header[0] == 0x1f && header[1] == 0x8b {
        return Some(ArchiveCompression::Gzip);
    }
    if header.len() >= 263 && &header[257..262] == b"ustar" {
        return Some(ArchiveCompression::UncompressedTar);
    }
    None
}

fn is_gnu_date_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 10
        && bytes[0..4].iter().all(u8::is_ascii_digit)
        && bytes[4] == b'-'
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && bytes[7] == b'-'
        && bytes[8..10].iter().all(u8::is_ascii_digit)
}

fn is_time_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    match bytes.len() {
        5 => {
            bytes[0..2].iter().all(u8::is_ascii_digit)
                && bytes[2] == b':'
                && bytes[3..5].iter().all(u8::is_ascii_digit)
        }
        8 => {
            bytes[0..2].iter().all(u8::is_ascii_digit)
                && bytes[2] == b':'
                && bytes[3..5].iter().all(u8::is_ascii_digit)
                && bytes[5] == b':'
                && bytes[6..8].iter().all(u8::is_ascii_digit)
        }
        _ => false,
    }
}

fn is_four_digit_year(token: &str) -> bool {
    token.len() == 4 && token.bytes().all(|b| b.is_ascii_digit())
}

fn is_day_of_month(token: &str) -> bool {
    if token.is_empty() || token.len() > 2 || !token.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    token.parse::<u8>().is_ok_and(|day| (1..=31).contains(&day))
}

fn is_month_name(token: &str) -> bool {
    let trimmed = token.trim_end_matches('.');
    trimmed.len() >= 3
        && trimmed.chars().all(char::is_alphabetic)
        && !trimmed.bytes().all(|b| b.is_ascii_digit())
}

struct TokenSpan<'a> {
    text: &'a str,
    end: usize,
}

fn tokenize_whitespace_spans(line: &str) -> Vec<TokenSpan<'_>> {
    let bytes = line.as_bytes();
    let mut tokens = Vec::new();
    let mut idx = 0usize;
    while idx < bytes.len() {
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() {
            break;
        }
        let start = idx;
        while idx < bytes.len() && !bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        tokens.push(TokenSpan {
            text: &line[start..idx],
            end: idx,
        });
    }
    tokens
}

fn validate_tar_entry_path(raw_path: &str, kind: TarEntryKind) -> Result<String, CoreError> {
    if raw_path.is_empty() {
        return Err(CoreError::PathTraversalDenied(
            "archive entry has empty path".to_owned(),
        ));
    }
    if raw_path.chars().any(char::is_control) {
        return Err(CoreError::PathTraversalDenied(
            "archive entry path contains control or NUL character".to_owned(),
        ));
    }
    if raw_path.contains("->") {
        return Err(CoreError::PathTraversalDenied(format!(
            "archive entry path contains forbidden link syntax: {raw_path}"
        )));
    }
    if raw_path.contains('\\') {
        return Err(CoreError::PathTraversalDenied(format!(
            "archive entry path contains forbidden backslash: {raw_path}"
        )));
    }
    if raw_path.starts_with('/') {
        return Err(CoreError::PathTraversalDenied(format!(
            "archive entry path must not be absolute: {raw_path}"
        )));
    }
    let bytes = raw_path.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' {
        return Err(CoreError::PathTraversalDenied(format!(
            "archive entry path must not contain drive prefix: {raw_path}"
        )));
    }
    let mut non_dot_segments = 0usize;
    for segment in raw_path.split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            return Err(CoreError::PathTraversalDenied(format!(
                "archive entry path contains '..' traversal segment: {raw_path}"
            )));
        }
        if segment.contains(':') {
            return Err(CoreError::PathTraversalDenied(format!(
                "archive entry path segment contains forbidden ':': {raw_path}"
            )));
        }
        non_dot_segments = non_dot_segments.saturating_add(1);
    }
    if kind == TarEntryKind::RegularFile && non_dot_segments == 0 {
        return Err(CoreError::PathTraversalDenied(format!(
            "archive regular file entry has degenerate path: {raw_path}"
        )));
    }
    Ok(raw_path.to_owned())
}

fn parse_tar_listing_line(raw_line: &str) -> Result<TarListEntry, CoreError> {
    let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
    if line.chars().any(char::is_control) {
        return Err(CoreError::PathTraversalDenied(
            "archive listing line contains control or NUL characters".to_owned(),
        ));
    }
    let tokens = tokenize_whitespace_spans(line);
    let Some(mode_tok) = tokens.first() else {
        return Err(CoreError::InvalidInput(
            "empty archive listing line".to_owned(),
        ));
    };
    if mode_tok.text.len() < 10 {
        return Err(CoreError::InvalidInput(format!(
            "malformed tar mode field: {}",
            mode_tok.text
        )));
    }
    let type_byte = mode_tok.text.as_bytes()[0];
    let kind = match type_byte {
        b'-' => TarEntryKind::RegularFile,
        b'd' => TarEntryKind::Directory,
        other => {
            return Err(CoreError::PathTraversalDenied(format!(
                "archive entry type '{}' is forbidden (only regular files and directories allowed)",
                char::from(other)
            )));
        }
    };

    let mut matched: Option<(u64, usize)> = None;
    for k in 3..tokens.len() {
        if k + 1 < tokens.len()
            && is_gnu_date_token(tokens[k].text)
            && is_time_token(tokens[k + 1].text)
            && let Ok(size) = tokens[k - 1].text.parse::<u64>()
        {
            matched = Some((size, tokens[k + 1].end));
            break;
        }
        if k + 2 < tokens.len()
            && ((is_month_name(tokens[k].text) && is_day_of_month(tokens[k + 1].text))
                || (is_day_of_month(tokens[k].text) && is_month_name(tokens[k + 1].text)))
            && (is_four_digit_year(tokens[k + 2].text) || is_time_token(tokens[k + 2].text))
            && let Ok(size) = tokens[k - 1].text.parse::<u64>()
        {
            matched = Some((size, tokens[k + 2].end));
            break;
        }
    }

    let Some((size_bytes, after_timestamp)) = matched else {
        return Err(CoreError::InvalidInput(format!(
            "unrecognized tar listing entry format: {}",
            truncate_utf8_bytes(line, 120)
        )));
    };
    let tail = line.get(after_timestamp..).unwrap_or("");
    let raw_path = tail.strip_prefix(' ').unwrap_or(tail.trim_start());
    let path = validate_tar_entry_path(raw_path, kind)?;
    Ok(TarListEntry {
        kind,
        size_bytes,
        path,
    })
}

fn validate_tar_listing_output(
    stdout_bytes: &[u8],
    stdout_truncated: bool,
) -> Result<Vec<TarListEntry>, CoreError> {
    if stdout_truncated {
        return Err(CoreError::InvalidInput(
            "archive listing output exceeded safety byte limit".to_owned(),
        ));
    }
    if stdout_bytes.contains(&0u8) {
        return Err(CoreError::PathTraversalDenied(
            "archive listing contains NUL byte".to_owned(),
        ));
    }
    let listing = String::from_utf8(stdout_bytes.to_vec())
        .map_err(|_| CoreError::InvalidInput("archive listing is not valid UTF-8".to_owned()))?;
    let mut entries = Vec::new();
    let mut total_declared_bytes = 0u64;
    for raw_line in listing.split('\n') {
        if raw_line.trim().is_empty() {
            continue;
        }
        if entries.len() >= MAX_PAPER_ARCHIVE_ENTRIES {
            return Err(CoreError::InvalidInput(format!(
                "archive entry count exceeds limit {MAX_PAPER_ARCHIVE_ENTRIES}"
            )));
        }
        let entry = parse_tar_listing_line(raw_line)?;
        total_declared_bytes = total_declared_bytes
            .checked_add(entry.size_bytes)
            .ok_or_else(|| {
                CoreError::InvalidInput(
                    "archive cumulative uncompressed size overflowed u64".to_owned(),
                )
            })?;
        if total_declared_bytes > MAX_PAPER_EXTRACTED_BYTES {
            return Err(CoreError::InvalidInput(format!(
                "archive cumulative uncompressed size {total_declared_bytes} exceeds limit {MAX_PAPER_EXTRACTED_BYTES}"
            )));
        }
        entries.push(entry);
    }
    if entries.is_empty() {
        return Err(CoreError::InvalidInput(
            "archive contains no entries".to_owned(),
        ));
    }
    Ok(entries)
}

fn is_unrecognized_tar_flag_error(stderr: &[u8]) -> bool {
    let lower = String::from_utf8_lossy(stderr).to_ascii_lowercase();
    lower.contains("unrecognized option")
        || lower.contains("unknown option")
        || lower.contains("illegal option")
        || lower.contains("invalid option")
}

fn workspace_relative_tar_path(
    canon_ws_root: &Path,
    target_path: &Path,
) -> Result<String, CoreError> {
    let rel = path_to_posix_rel(canon_ws_root, target_path)?;
    if rel.is_empty() || rel == "." {
        return Err(CoreError::PathTraversalDenied(
            "tar operand must refer to a strict workspace-relative subpath".to_owned(),
        ));
    }
    if rel.starts_with('/') || rel.contains('\\') || rel.contains(':') {
        return Err(CoreError::PathTraversalDenied(format!(
            "tar operand contains forbidden drive or path separator: {rel}"
        )));
    }
    if rel.starts_with('-') {
        Ok(format!("./{rel}"))
    } else {
        Ok(rel)
    }
}

async fn pre_inspect_and_extract_archive(
    tar_bin: &str,
    tar_timeout: Duration,
    archive_path: &Path,
    compression: ArchiveCompression,
    canon_ws_root: &Path,
    doc_id: &str,
) -> Result<PathBuf, CoreError> {
    let tar_cwd = strip_windows_verbatim_prefix(canon_ws_root);
    let archive_arg = workspace_relative_tar_path(canon_ws_root, archive_path)?;
    let list_flag = match compression {
        ArchiveCompression::Gzip => "-tvzf",
        ArchiveCompression::UncompressedTar => "-tvf",
    };
    let list_args = vec![list_flag.to_owned(), archive_arg.clone()];
    let list_outcome = run_bounded_subprocess(
        tar_bin,
        &list_args,
        Some(tar_cwd.as_path()),
        tar_timeout,
        MAX_TAR_LIST_OUTPUT_BYTES,
        MAX_SUBPROCESS_STDERR_BYTES,
        "tar_not_found",
    )
    .await?;
    if !list_outcome.success {
        let stderr_msg = sanitize_short_stderr(&list_outcome.stderr, 256);
        return Err(CoreError::ExecutionFailure(format!(
            "tar archive pre-inspection failed: {stderr_msg}"
        )));
    }
    let _validated_entries =
        validate_tar_listing_output(&list_outcome.stdout, list_outcome.stdout_truncated)?;

    let extract_dir = prepare_clean_extract_dir(canon_ws_root, doc_id)?;
    let extract_dir_arg = workspace_relative_tar_path(canon_ws_root, &extract_dir)?;
    let extract_flag = match compression {
        ArchiveCompression::Gzip => "-xzf",
        ArchiveCompression::UncompressedTar => "-xf",
    };
    let hardened_args = vec![
        extract_flag.to_owned(),
        archive_arg.clone(),
        "-C".to_owned(),
        extract_dir_arg.clone(),
        "--no-same-owner".to_owned(),
        "--no-same-permissions".to_owned(),
    ];
    let mut extract_outcome = run_bounded_subprocess(
        tar_bin,
        &hardened_args,
        Some(tar_cwd.as_path()),
        tar_timeout,
        MAX_SUBPROCESS_STDOUT_BYTES,
        MAX_SUBPROCESS_STDERR_BYTES,
        "tar_not_found",
    )
    .await?;

    if !extract_outcome.success && is_unrecognized_tar_flag_error(&extract_outcome.stderr) {
        let retry_dir = prepare_clean_extract_dir(canon_ws_root, doc_id)?;
        let retry_dir_arg = workspace_relative_tar_path(canon_ws_root, &retry_dir)?;
        let fallback_args = vec![
            extract_flag.to_owned(),
            archive_arg,
            "-C".to_owned(),
            retry_dir_arg,
        ];
        extract_outcome = run_bounded_subprocess(
            tar_bin,
            &fallback_args,
            Some(tar_cwd.as_path()),
            tar_timeout,
            MAX_SUBPROCESS_STDOUT_BYTES,
            MAX_SUBPROCESS_STDERR_BYTES,
            "tar_not_found",
        )
        .await?;
    }

    if !extract_outcome.success {
        let _ = remove_dir_tree_no_follow(&extract_dir, canon_ws_root);
        let stderr_msg = sanitize_short_stderr(&extract_outcome.stderr, 256);
        return Err(CoreError::ExecutionFailure(format!(
            "tar archive extraction failed: {stderr_msg}"
        )));
    }
    Ok(extract_dir)
}

fn file_contains_documentclass(path: &Path) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    let mut buf = Vec::new();
    let limit = u64::try_from(MAX_TEX_SNIFF_BYTES).unwrap_or(u64::MAX);
    if file.take(limit).read_to_end(&mut buf).is_err() {
        return false;
    }
    let text = String::from_utf8_lossy(&buf);
    let stripped = strip_latex_comments(&text);
    stripped.contains("\\documentclass")
}

fn path_to_posix_rel(root: &Path, path: &Path) -> Result<String, CoreError> {
    let rel = path.strip_prefix(root).map_err(|_| {
        CoreError::PathTraversalDenied(
            "extracted path does not reside under extract root".to_owned(),
        )
    })?;
    let mut parts = Vec::new();
    for component in rel.components() {
        match component {
            std::path::Component::Normal(os_str) => {
                let s = os_str.to_str().ok_or_else(|| {
                    CoreError::InvalidInput("extracted path is not valid UTF-8".to_owned())
                })?;
                parts.push(s);
            }
            std::path::Component::CurDir => {}
            _ => {
                return Err(CoreError::PathTraversalDenied(
                    "extracted path contains illegal component".to_owned(),
                ));
            }
        }
    }
    Ok(parts.join("/"))
}

fn audit_extracted_dir_and_select_main_tex(
    extract_dir: &Path,
    canon_ws_root: &Path,
) -> Result<TexCandidate, CoreError> {
    let root_meta = std::fs::symlink_metadata(extract_dir).map_err(|err| {
        CoreError::StorageFailure(format!("failed to inspect extracted root: {err}"))
    })?;
    if is_symlink_or_reparse(&root_meta) || !root_meta.file_type().is_dir() {
        return Err(CoreError::PathTraversalDenied(
            "extracted root is not a real directory".to_owned(),
        ));
    }
    let canon_extract = extract_dir.canonicalize().map_err(|err| {
        CoreError::StorageFailure(format!("failed to canonicalize extracted root: {err}"))
    })?;
    if !canon_extract.starts_with(canon_ws_root) {
        return Err(CoreError::PathTraversalDenied(
            "extracted root escapes workspace_root".to_owned(),
        ));
    }

    let mut stack = vec![canon_extract.clone()];
    let mut file_count = 0usize;
    let mut total_bytes = 0u64;
    let mut tex_candidates = Vec::new();
    let mut dirs_visited = 0usize;

    while let Some(dir) = stack.pop() {
        dirs_visited = dirs_visited.saturating_add(1);
        if dirs_visited > MAX_PAPER_ARCHIVE_ENTRIES.saturating_add(1) {
            return Err(CoreError::InvalidInput(format!(
                "extracted directory count exceeds limit {MAX_PAPER_ARCHIVE_ENTRIES}"
            )));
        }
        let read_dir = std::fs::read_dir(&dir).map_err(|err| {
            CoreError::StorageFailure(format!("failed to read extracted directory: {err}"))
        })?;
        for entry_res in read_dir {
            let entry = entry_res.map_err(|err| {
                CoreError::StorageFailure(format!("failed to iterate extracted directory: {err}"))
            })?;
            let child_path = entry.path();
            let meta = std::fs::symlink_metadata(&child_path).map_err(|err| {
                CoreError::StorageFailure(format!("failed to inspect extracted entry: {err}"))
            })?;
            if is_symlink_or_reparse(&meta) {
                return Err(CoreError::PathTraversalDenied(
                    "extracted archive contains forbidden symlink or reparse point".to_owned(),
                ));
            }
            let canon_child = child_path.canonicalize().map_err(|err| {
                CoreError::StorageFailure(format!("failed to canonicalize extracted entry: {err}"))
            })?;
            if !canon_child.starts_with(&canon_extract) {
                return Err(CoreError::PathTraversalDenied(
                    "extracted archive entry escapes extract directory".to_owned(),
                ));
            }
            if meta.file_type().is_dir() {
                stack.push(canon_child);
            } else if meta.file_type().is_file() {
                file_count = file_count.saturating_add(1);
                if file_count > MAX_PAPER_ARCHIVE_ENTRIES {
                    return Err(CoreError::InvalidInput(format!(
                        "extracted file count exceeds limit {MAX_PAPER_ARCHIVE_ENTRIES}"
                    )));
                }
                total_bytes = total_bytes.checked_add(meta.len()).ok_or_else(|| {
                    CoreError::InvalidInput("extracted total bytes overflowed u64".to_owned())
                })?;
                if total_bytes > MAX_PAPER_EXTRACTED_BYTES {
                    return Err(CoreError::InvalidInput(format!(
                        "extracted total bytes {total_bytes} exceeds limit {MAX_PAPER_EXTRACTED_BYTES}"
                    )));
                }
                if canon_child
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("tex"))
                {
                    let rel_posix = path_to_posix_rel(&canon_extract, &canon_child)?;
                    let has_documentclass = file_contains_documentclass(&canon_child);
                    tex_candidates.push(TexCandidate {
                        rel_posix,
                        byte_size: meta.len(),
                        abs_path: canon_child,
                        has_documentclass,
                    });
                }
            } else {
                return Err(CoreError::PathTraversalDenied(
                    "extracted archive contains non-regular special file".to_owned(),
                ));
            }
        }
    }

    tex_candidates.sort_by(|left, right| {
        right
            .has_documentclass
            .cmp(&left.has_documentclass)
            .then_with(|| right.byte_size.cmp(&left.byte_size))
            .then_with(|| left.rel_posix.cmp(&right.rel_posix))
    });

    tex_candidates.into_iter().next().ok_or_else(|| {
        CoreError::NotFound("extracted archive contains no .tex source files".to_owned())
    })
}

fn expand_tex_from_file(
    abs_tex_path: &Path,
    limits: &PaperParseLimits,
) -> Result<String, CoreError> {
    let parent_dir = abs_tex_path.parent().ok_or_else(|| {
        CoreError::InvalidInput("LaTeX file path has no parent directory".to_owned())
    })?;
    let file_name = abs_tex_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| CoreError::InvalidInput("LaTeX file name is not valid UTF-8".to_owned()))?;
    expand_latex_inputs(parent_dir, file_name, limits)
}

fn read_raw_tex_file_bounded(path: &Path, max_bytes: usize) -> Result<String, CoreError> {
    let file = File::open(path).map_err(|err| {
        CoreError::StorageFailure(format!("failed to open raw LaTeX file: {err}"))
    })?;
    let cap = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut bytes = Vec::new();
    file.take(cap).read_to_end(&mut bytes).map_err(|err| {
        CoreError::StorageFailure(format!("failed to read raw LaTeX file: {err}"))
    })?;
    if bytes.is_empty() {
        return Err(CoreError::InvalidInput(
            "downloaded LaTeX source is empty".to_owned(),
        ));
    }
    if bytes.len() > max_bytes {
        return Err(CoreError::InvalidInput(format!(
            "raw LaTeX source exceeds max_total_bytes limit ({max_bytes})"
        )));
    }
    if bytes.starts_with(b"%PDF-") || bytes.contains(&0u8) {
        return Err(CoreError::InvalidInput(
            "downloaded arXiv source is binary rather than LaTeX or tar/gzip".to_owned(),
        ));
    }
    String::from_utf8(bytes).map_err(|err| {
        CoreError::InvalidInput(format!(
            "downloaded arXiv source is neither tar/gzip nor valid UTF-8 LaTeX: {err}"
        ))
    })
}

struct ArchiveLoadSpec<'a> {
    canon_ws_root: &'a Path,
    doc_id: &'a str,
    archive_path: &'a Path,
    compression: ArchiveCompression,
    source_kind: PaperSourceKind,
    source_ref: String,
    source_sha256: String,
}

async fn load_archive_source(
    ctx: &PaperServiceContext<'_>,
    spec: ArchiveLoadSpec<'_>,
) -> Result<ExtractedPaperSource, CoreError> {
    let extract_dir = pre_inspect_and_extract_archive(
        &ctx.config.tar_bin,
        ctx.config.tar_timeout,
        spec.archive_path,
        spec.compression,
        spec.canon_ws_root,
        spec.doc_id,
    )
    .await?;

    let main_tex = match audit_extracted_dir_and_select_main_tex(&extract_dir, spec.canon_ws_root) {
        Ok(candidate) => candidate,
        Err(err) => {
            let _ = remove_dir_tree_no_follow(&extract_dir, spec.canon_ws_root);
            return Err(err);
        }
    };

    let expanded_tex = expand_tex_from_file(&main_tex.abs_path, &ctx.config.parse_limits)?;
    Ok(ExtractedPaperSource {
        source_kind: spec.source_kind,
        source_ref: spec.source_ref,
        source_sha256: spec.source_sha256,
        main_source_file: main_tex.rel_posix,
        expanded_tex,
    })
}

fn finalize_downloaded_part(
    part_path: &Path,
    cache_path: &Path,
    canon_ws_root: &Path,
) -> Result<PathBuf, CoreError> {
    let Some((_, part_len)) =
        verify_contained_existing_file(part_path, canon_ws_root, "arxiv download part file")?
    else {
        return Err(CoreError::ExecutionFailure(
            "arxiv fetcher succeeded without writing output file".to_owned(),
        ));
    };
    if part_len == 0 {
        let _ = std::fs::remove_file(part_path);
        return Err(CoreError::ExecutionFailure(
            "downloaded arXiv source is empty".to_owned(),
        ));
    }
    let max_archive_u64 = u64::try_from(MAX_PAPER_ARCHIVE_BYTES).unwrap_or(u64::MAX);
    if part_len > max_archive_u64 {
        let _ = std::fs::remove_file(part_path);
        return Err(CoreError::InvalidInput(format!(
            "downloaded arXiv source size {part_len} exceeds limit {MAX_PAPER_ARCHIVE_BYTES}"
        )));
    }

    if let Some((_, existing_len)) =
        verify_contained_existing_file(cache_path, canon_ws_root, "arxiv cache file")?
        && existing_len == 0
    {
        let _ = std::fs::remove_file(cache_path);
    }

    match std::fs::rename(part_path, cache_path) {
        Ok(()) => {}
        Err(rename_err) => {
            let _ = std::fs::remove_file(part_path);
            if let Ok(Some((existing_canon, existing_len))) =
                verify_contained_existing_file(cache_path, canon_ws_root, "arxiv cache file")
                && existing_len > 0
                && existing_len <= max_archive_u64
            {
                return Ok(existing_canon);
            }
            return Err(CoreError::StorageFailure(format!(
                "failed to finalize downloaded arXiv cache file: {rename_err}"
            )));
        }
    }

    let Some((canon_cache, _)) =
        verify_contained_existing_file(cache_path, canon_ws_root, "arxiv cache file")?
    else {
        return Err(CoreError::StorageFailure(
            "finalized arXiv cache file vanished".to_owned(),
        ));
    };
    Ok(canon_cache)
}

async fn load_arxiv_source(
    ctx: &PaperServiceContext<'_>,
    canon_ws_root: &Path,
    doc_id: &str,
    validated_arxiv_id: &str,
) -> Result<ExtractedPaperSource, CoreError> {
    let safe_id = sanitize_arxiv_cache_id(validated_arxiv_id);
    let cache_dir =
        ensure_contained_dir(canon_ws_root, &[".siftrun", "papers", "arxiv", &safe_id])?;
    let cache_path = cache_dir.join("source.tar.gz");
    let max_archive_u64 = u64::try_from(MAX_PAPER_ARCHIVE_BYTES).unwrap_or(u64::MAX);

    let cached_file =
        match verify_contained_existing_file(&cache_path, canon_ws_root, "arxiv cache file")? {
            Some((_, len)) if len > max_archive_u64 => {
                return Err(CoreError::InvalidInput(format!(
                    "cached arXiv source size {len} exceeds limit {MAX_PAPER_ARCHIVE_BYTES}"
                )));
            }
            Some((canon_cache, len)) if len > 0 => canon_cache,
            _ => {
                let part_name = format!(
                    "source.tar.gz.part.{}.{}",
                    std::process::id(),
                    ctx.clock.now_epoch_ms().unsigned_abs()
                );
                let part_path = cache_dir.join(part_name);
                let _ = std::fs::remove_file(&part_path);
                let fetch_result = ctx
                    .fetcher
                    .fetch_arxiv_source(
                        validated_arxiv_id,
                        &part_path,
                        ctx.config.fetch_timeout,
                        MAX_PAPER_ARCHIVE_BYTES,
                    )
                    .await;
                if let Err(err) = fetch_result {
                    let _ = std::fs::remove_file(&part_path);
                    return Err(err);
                }
                finalize_downloaded_part(&part_path, &cache_path, canon_ws_root)?
            }
        };

    let (source_sha256, total_len, header) =
        hash_and_sniff_file_bounded(&cached_file, MAX_PAPER_ARCHIVE_BYTES)?;
    if total_len == 0 {
        return Err(CoreError::InvalidInput(
            "cached arXiv source file is empty".to_owned(),
        ));
    }
    if let Some(compression) = detect_archive_compression(&header) {
        return load_archive_source(
            ctx,
            ArchiveLoadSpec {
                canon_ws_root,
                doc_id,
                archive_path: &cached_file,
                compression,
                source_kind: PaperSourceKind::Arxiv,
                source_ref: validated_arxiv_id.to_owned(),
                source_sha256,
            },
        )
        .await;
    }

    let raw_tex = read_raw_tex_file_bounded(&cached_file, ctx.config.parse_limits.max_total_bytes)?;
    Ok(ExtractedPaperSource {
        source_kind: PaperSourceKind::Arxiv,
        source_ref: validated_arxiv_id.to_owned(),
        source_sha256,
        main_source_file: format!("{validated_arxiv_id}.tex"),
        expanded_tex: raw_tex,
    })
}

fn resolve_import_doc_id(
    requested_doc_id: Option<&str>,
    source: &PaperImportSource,
) -> Result<String, CoreError> {
    if let Some(doc_id) = requested_doc_id {
        validate_doc_id(doc_id)?;
        return Ok(doc_id.to_owned());
    }
    match source {
        PaperImportSource::Arxiv(raw_id) => validate_arxiv_id(raw_id),
        PaperImportSource::LocalTex(raw_rel) | PaperImportSource::LocalTarGz(raw_rel) => {
            let normalized = validate_strict_relative_source_path(raw_rel)?;
            let hash = sha256_hex(normalized.as_bytes());
            Ok(format!("paper_{}", &hash[..16]))
        }
    }
}

fn compute_line_start(source: &str, byte_offset: usize) -> u32 {
    let clamped = byte_offset.min(source.len());
    let lines_before = source.as_bytes()[..clamped]
        .iter()
        .filter(|&&b| b == b'\n')
        .count();
    u32::try_from(lines_before.saturating_add(1)).unwrap_or(u32::MAX)
}

fn collapse_clean_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_ws = true;
    for ch in input.chars() {
        if ch.is_control() || ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn parse_balanced_braces_simple(input: &str, open_pos: usize) -> Option<(&str, usize)> {
    let bytes = input.as_bytes();
    if bytes.get(open_pos) != Some(&b'{') {
        return None;
    }
    let mut depth = 1usize;
    let mut idx = open_pos + 1;
    while idx < bytes.len() {
        match bytes[idx] {
            b'\\' => {
                let next_step = input[idx + 1..].chars().next().map_or(0, char::len_utf8);
                idx = idx.saturating_add(1).saturating_add(next_step);
            }
            b'{' => {
                depth = depth.saturating_add(1);
                idx += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some((&input[open_pos + 1..idx], idx + 1));
                }
                idx += 1;
            }
            byte if byte < 0x80 => {
                idx += 1;
            }
            _ => {
                let step = input[idx..].chars().next().map_or(1, char::len_utf8);
                idx += step;
            }
        }
    }
    None
}

fn extract_latex_title(tex: &str) -> Option<String> {
    let stripped = strip_latex_comments(tex);
    let bytes = stripped.as_bytes();
    let needle = b"\\title";
    let mut idx = 0usize;
    while idx + needle.len() < bytes.len() {
        if bytes[idx..].starts_with(needle) {
            let after_cmd = idx + needle.len();
            if bytes.get(after_cmd).is_some_and(u8::is_ascii_alphabetic) {
                idx += 1;
                continue;
            }
            let mut pos = after_cmd;
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if bytes.get(pos) == Some(&b'[') {
                pos += 1;
                while pos < bytes.len() && bytes[pos] != b']' {
                    pos += 1;
                }
                if pos < bytes.len() {
                    pos += 1;
                }
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
            }
            if let Some((raw_title, _)) = parse_balanced_braces_simple(&stripped, pos) {
                let no_breaks = raw_title.replace("\\\\", " ");
                let cleaned = strip_simple_title_macros(&no_breaks);
                let normalized = collapse_clean_whitespace(&cleaned);
                if !normalized.is_empty() {
                    return Some(truncate_utf8_bytes(&normalized, MAX_PAPER_TITLE_BYTES));
                }
            }
        }
        idx += 1;
    }
    None
}

fn strip_simple_title_macros(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' {
            let mut end = idx + 1;
            while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                end += 1;
            }
            if end > idx + 1 {
                let cmd = &input[idx + 1..end];
                if matches!(
                    cmd,
                    "textbf" | "emph" | "textit" | "texttt" | "textrm" | "textsc" | "text"
                ) {
                    idx = end;
                    continue;
                }
                if matches!(cmd, "thanks" | "footnote" | "label") {
                    let mut pos = end;
                    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                        pos += 1;
                    }
                    if let Some((_, after)) = parse_balanced_braces_simple(input, pos) {
                        idx = after;
                        continue;
                    }
                }
                idx = end;
                continue;
            }
            if let Some(ch) = input[idx + 1..].chars().next() {
                out.push(ch);
                idx += 1 + ch.len_utf8();
                continue;
            }
            break;
        }
        if matches!(bytes[idx], b'{' | b'}') {
            idx += 1;
            continue;
        }
        if let Some(ch) = input[idx..].chars().next() {
            out.push(ch);
            idx += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn floor_char_boundary(input: &str, mut index: usize) -> usize {
    if index >= input.len() {
        return input.len();
    }
    while index > 0 && !input.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn extract_section_label(raw_tex: &str, byte_start: usize, byte_end: usize) -> Option<String> {
    let start = floor_char_boundary(raw_tex, byte_start.min(raw_tex.len()));
    let capped_end = byte_end.min(raw_tex.len()).min(start.saturating_add(512));
    let end = floor_char_boundary(raw_tex, capped_end);
    if start >= end {
        return None;
    }
    let slice = strip_latex_comments(&raw_tex[start..end]);
    let stop_at = slice
        .find("\\begin{")
        .or_else(|| slice.find("\n\n"))
        .unwrap_or(slice.len());
    let header_window = &slice[..stop_at];
    let label_pos = header_window.find("\\label")?;
    let mut pos = label_pos + 6;
    let bytes = header_window.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let (raw_label, _) = parse_balanced_braces_simple(header_window, pos)?;
    let trimmed = raw_label.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn split_pm_right_side(raw_cell: &str) -> Option<&str> {
    let bytes = raw_cell.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' && raw_cell[idx..].starts_with("\\pm") {
            let after = idx + 3;
            if !bytes.get(after).is_some_and(u8::is_ascii_alphabetic) {
                return Some(&raw_cell[after..]);
            }
        }
        if raw_cell[idx..].starts_with('±') {
            return Some(&raw_cell[idx + '±'.len_utf8()..]);
        }
        if raw_cell[idx..].starts_with("+/-") {
            return Some(&raw_cell[idx + 3..]);
        }
        let step = raw_cell[idx..].chars().next().map_or(1, char::len_utf8);
        idx += step;
    }
    None
}

fn skip_optional_brackets_simple(input: &str, open_pos: usize) -> usize {
    let bytes = input.as_bytes();
    if bytes.get(open_pos) != Some(&b'[') {
        return open_pos;
    }
    let mut depth = 1usize;
    let mut idx = open_pos + 1;
    while idx < bytes.len() {
        match bytes[idx] {
            b'\\' => {
                let next_step = input[idx + 1..].chars().next().map_or(0, char::len_utf8);
                idx = idx.saturating_add(1).saturating_add(next_step);
            }
            b'[' => {
                depth = depth.saturating_add(1);
                idx += 1;
            }
            b']' => {
                depth -= 1;
                idx += 1;
                if depth == 0 {
                    return idx;
                }
            }
            byte if byte < 0x80 => {
                idx += 1;
            }
            _ => {
                let step = input[idx..].chars().next().map_or(1, char::len_utf8);
                idx += step;
            }
        }
    }
    bytes.len()
}

fn strip_latex_tolerance_markup(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut idx = 0usize;
    while idx < bytes.len() {
        match bytes[idx] {
            b'\\' => {
                let mut end = idx + 1;
                while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                    end += 1;
                }
                if end > idx + 1 {
                    let cmd = &input[idx + 1..end];
                    if matches!(cmd, "textcolor" | "colorbox") {
                        let mut pos = end;
                        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                            pos += 1;
                        }
                        if bytes.get(pos) == Some(&b'[') {
                            pos = skip_optional_brackets_simple(input, pos);
                            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                                pos += 1;
                            }
                        }
                        if let Some((_, after_color)) = parse_balanced_braces_simple(input, pos) {
                            idx = after_color;
                            continue;
                        }
                        idx = end;
                        continue;
                    }
                    if matches!(
                        cmd,
                        "label"
                            | "cite"
                            | "citep"
                            | "citet"
                            | "ref"
                            | "footnote"
                            | "textsuperscript"
                            | "color"
                            | "cellcolor"
                            | "rowcolor"
                            | "hspace"
                            | "vspace"
                            | "phantom"
                            | "hphantom"
                            | "vphantom"
                    ) {
                        let mut pos = end;
                        if bytes.get(pos) == Some(&b'*') {
                            pos += 1;
                        }
                        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                            pos += 1;
                        }
                        if bytes.get(pos) == Some(&b'[') {
                            pos = skip_optional_brackets_simple(input, pos);
                            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                                pos += 1;
                            }
                        }
                        if let Some((_, after_arg)) = parse_balanced_braces_simple(input, pos) {
                            idx = after_arg;
                            continue;
                        }
                        idx = pos;
                        continue;
                    }
                    if matches!(cmd, "quad" | "qquad" | "enspace" | "thinspace") {
                        out.push(' ');
                    }
                    idx = end;
                    continue;
                }
                if let Some(&next_byte) = bytes.get(idx + 1) {
                    match next_byte {
                        b'%' => {
                            out.push('%');
                            idx += 2;
                        }
                        b' ' | b',' | b';' | b':' => {
                            out.push(' ');
                            idx += 2;
                        }
                        b'!' => {
                            idx += 2;
                        }
                        _ => {
                            let step = input[idx + 1..].chars().next().map_or(0, char::len_utf8);
                            idx += 1 + step;
                        }
                    }
                    continue;
                }
                break;
            }
            b'$' | b'{' | b'}' => {
                idx += 1;
            }
            b'~' => {
                out.push(' ');
                idx += 1;
            }
            byte if byte < 0x80 => {
                out.push(char::from(byte));
                idx += 1;
            }
            _ => {
                if let Some(ch) = input[idx..].chars().next() {
                    if ch == '\u{2212}' {
                        out.push('-');
                    } else {
                        out.push(ch);
                    }
                    idx += ch.len_utf8();
                } else {
                    break;
                }
            }
        }
    }
    out
}

fn is_valid_float_lexeme(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut idx = 0usize;
    if matches!(bytes[idx], b'+' | b'-') {
        idx += 1;
    }
    let mut digits_before_dot = 0usize;
    while idx < bytes.len() && bytes[idx].is_ascii_digit() {
        digits_before_dot += 1;
        idx += 1;
    }
    let mut digits_after_dot = 0usize;
    if idx < bytes.len() && bytes[idx] == b'.' {
        idx += 1;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            digits_after_dot += 1;
            idx += 1;
        }
    }
    if digits_before_dot == 0 && digits_after_dot == 0 {
        return false;
    }
    if idx < bytes.len() && matches!(bytes[idx], b'e' | b'E') {
        idx += 1;
        if idx < bytes.len() && matches!(bytes[idx], b'+' | b'-') {
            idx += 1;
        }
        let mut exp_digits = 0usize;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            exp_digits += 1;
            idx += 1;
        }
        if exp_digits == 0 {
            return false;
        }
    }
    idx == bytes.len()
}

fn extract_tolerance_from_raw_cell(raw_cell: &str) -> Option<f64> {
    let stripped_comments = strip_latex_comments(raw_cell);
    let right = split_pm_right_side(&stripped_comments)?;
    let cleaned = strip_latex_tolerance_markup(right);
    let trimmed = cleaned.trim();
    let without_pct = trimmed.strip_suffix('%').map_or(trimmed, str::trim);
    if !is_valid_float_lexeme(without_pct) {
        return None;
    }
    let parsed = without_pct.parse::<f64>().ok()?;
    if parsed.is_finite() && parsed >= 0.0 {
        Some(normalize_zero(parsed))
    } else {
        None
    }
}

fn map_parsed_paper_to_records(
    doc_id: &str,
    workspace_id: &WorkspaceId,
    extracted: &ExtractedPaperSource,
    parsed: &ParsedPaper,
    imported_at_ms: i64,
) -> Result<(PaperDocRecord, Vec<PaperChunkRecord>, Vec<PaperClaimRecord>), CoreError> {
    let doc_hash_full = sha256_hex(doc_id.as_bytes());
    let doc_hash = &doc_hash_full[..DOC_HASH_PREFIX_LEN];

    let mut chunks = Vec::with_capacity(
        parsed
            .sections
            .len()
            .saturating_add(parsed.equations.len())
            .saturating_add(parsed.tables.len()),
    );

    for (idx, sec) in parsed.sections.iter().enumerate() {
        let ordinal = u32::try_from(idx).unwrap_or(u32::MAX);
        let chunk_id = format!("sec_{doc_hash}_{ordinal:04}_{}", sec.section_id);
        let label = extract_section_label(&extracted.expanded_tex, sec.byte_start, sec.byte_end);
        let title = if sec.title.trim().is_empty() {
            format!("Section {}", idx + 1)
        } else {
            sec.title.clone()
        };
        chunks.push(PaperChunkRecord {
            chunk_id,
            doc_id: doc_id.to_owned(),
            kind: PaperChunkKind::Section,
            ordinal,
            label,
            title,
            content: sec.text.clone(),
            source_file: Some(extracted.main_source_file.clone()),
            line_start: Some(compute_line_start(&extracted.expanded_tex, sec.byte_start)),
        });
    }

    for (idx, eq) in parsed.equations.iter().enumerate() {
        let ordinal = u32::try_from(idx).unwrap_or(u32::MAX);
        let chunk_id = format!("eq_{doc_hash}_{ordinal:04}");
        let title = match eq.label.as_deref() {
            Some(label) => format!("Equation ({label})"),
            None => format!("Equation {}", idx + 1),
        };
        let content = if eq.context.is_empty() {
            eq.latex.clone()
        } else {
            format!("{}\n{}", eq.context, eq.latex)
        };
        chunks.push(PaperChunkRecord {
            chunk_id,
            doc_id: doc_id.to_owned(),
            kind: PaperChunkKind::Equation,
            ordinal,
            label: eq.label.clone(),
            title,
            content,
            source_file: Some(extracted.main_source_file.clone()),
            line_start: Some(compute_line_start(&extracted.expanded_tex, eq.byte_start)),
        });
    }

    for (idx, table) in parsed.tables.iter().enumerate() {
        let ordinal = u32::try_from(idx).unwrap_or(u32::MAX);
        let chunk_id = format!("tab_{doc_hash}_{ordinal:04}");
        let label = table.label.clone().or_else(|| Some(table.table_id.clone()));
        let title = table
            .caption
            .clone()
            .filter(|c| !c.trim().is_empty())
            .unwrap_or_else(|| table.table_id.clone());
        chunks.push(PaperChunkRecord {
            chunk_id,
            doc_id: doc_id.to_owned(),
            kind: PaperChunkKind::Table,
            ordinal,
            label,
            title,
            content: table.summary_text.clone(),
            source_file: Some(extracted.main_source_file.clone()),
            line_start: Some(compute_line_start(
                &extracted.expanded_tex,
                table.byte_start,
            )),
        });
    }

    let mut claims = Vec::with_capacity(parsed.claims.len().min(MAX_PAPER_CLAIMS_PER_DOC));
    let mut seen_tuples = HashSet::new();
    for claim in &parsed.claims {
        if claims.len() >= MAX_PAPER_CLAIMS_PER_DOC {
            break;
        }
        let table_id = claim.table_id.trim();
        let method_label = claim.method_label.trim();
        let metric_name = claim.metric_name.trim();
        if table_id.is_empty()
            || method_label.is_empty()
            || metric_name.is_empty()
            || !claim.value.is_finite()
        {
            continue;
        }
        let dedup_key = (
            table_id.to_owned(),
            method_label.to_owned(),
            metric_name.to_owned(),
        );
        if !seen_tuples.insert(dedup_key) {
            continue;
        }
        let claim_idx = claims.len();
        let claim_sig =
            sha256_hex(format!("{doc_id}|{table_id}|{method_label}|{metric_name}").as_bytes());
        let claim_id = format!("clm_{doc_hash}_{claim_idx:04}_{}", &claim_sig[..8]);
        let goal = match claim.goal {
            ParsedClaimGoal::Min => GuardGoal::Min,
            ParsedClaimGoal::Max => GuardGoal::Max,
        };
        let tolerance = extract_tolerance_from_raw_cell(&claim.raw_cell);
        claims.push(PaperClaimRecord {
            claim_id,
            doc_id: doc_id.to_owned(),
            table_id: table_id.to_owned(),
            method_label: method_label.to_owned(),
            metric_name: metric_name.to_owned(),
            goal,
            expected_value: normalize_zero(claim.value),
            tolerance,
            unit: claim.unit.clone(),
            dataset: None,
            status: PaperClaimStatus::Unverified,
        });
    }

    let chunk_count = u32::try_from(chunks.len())
        .map_err(|_| CoreError::InvalidInput("paper chunk count exceeds u32 range".to_owned()))?;
    let claim_count = u32::try_from(claims.len())
        .map_err(|_| CoreError::InvalidInput("paper claim count exceeds u32 range".to_owned()))?;
    let title = extract_latex_title(&extracted.expanded_tex);
    let doc = PaperDocRecord {
        doc_id: doc_id.to_owned(),
        workspace_id: workspace_id.clone(),
        source_kind: extracted.source_kind,
        source_ref: extracted.source_ref.clone(),
        title,
        source_sha256: extracted.source_sha256.clone(),
        chunk_count,
        claim_count,
        imported_at_ms,
    };
    Ok((doc, chunks, claims))
}

pub async fn import_paper(
    ctx: &PaperServiceContext<'_>,
    request: &PaperImportRequest,
) -> Result<PaperDocRecord, CoreError> {
    let canon_ws_root = canonicalize_workspace_root(ctx.workspace_root)?;
    let doc_id = resolve_import_doc_id(request.doc_id.as_deref(), &request.source)?;

    let extracted = match &request.source {
        PaperImportSource::LocalTex(raw_rel) => {
            let (normalized_rel, canon_file) = resolve_contained_file(&canon_ws_root, raw_rel)?;
            let (_, file_len, _) =
                hash_and_sniff_file_bounded(&canon_file, MAX_PAPER_ARCHIVE_BYTES)?;
            if file_len == 0 {
                return Err(CoreError::InvalidInput(format!(
                    "LaTeX source file is empty: {normalized_rel}"
                )));
            }
            let expanded_tex = expand_tex_from_file(&canon_file, &ctx.config.parse_limits)?;
            let source_sha256 = sha256_hex(expanded_tex.as_bytes());
            ExtractedPaperSource {
                source_kind: PaperSourceKind::LocalTex,
                source_ref: normalized_rel.clone(),
                source_sha256,
                main_source_file: normalized_rel,
                expanded_tex,
            }
        }
        PaperImportSource::LocalTarGz(raw_rel) => {
            let (normalized_rel, canon_archive) = resolve_contained_file(&canon_ws_root, raw_rel)?;
            let (source_sha256, file_len, header) =
                hash_and_sniff_file_bounded(&canon_archive, MAX_PAPER_ARCHIVE_BYTES)?;
            if file_len == 0 {
                return Err(CoreError::InvalidInput(format!(
                    "archive file is empty: {normalized_rel}"
                )));
            }
            let compression = detect_archive_compression(&header).ok_or_else(|| {
                CoreError::InvalidInput(format!(
                    "archive file does not have valid gzip or tar header: {normalized_rel}"
                ))
            })?;
            load_archive_source(
                ctx,
                ArchiveLoadSpec {
                    canon_ws_root: &canon_ws_root,
                    doc_id: &doc_id,
                    archive_path: &canon_archive,
                    compression,
                    source_kind: PaperSourceKind::LocalTarGz,
                    source_ref: normalized_rel,
                    source_sha256,
                },
            )
            .await?
        }
        PaperImportSource::Arxiv(raw_arxiv_id) => {
            let validated = validate_arxiv_id(raw_arxiv_id)?;
            load_arxiv_source(ctx, &canon_ws_root, &doc_id, &validated).await?
        }
    };

    let parsed = parse_latex_paper(
        &doc_id,
        &extracted.expanded_tex,
        request.preferred_method.as_deref(),
        &ctx.config.parse_limits,
    );
    let imported_at_ms = ctx.clock.now_epoch_ms();
    let (doc, chunks, claims) = map_parsed_paper_to_records(
        &doc_id,
        ctx.workspace_id,
        &extracted,
        &parsed,
        imported_at_ms,
    )?;
    ctx.store
        .replace_paper_doc_and_contents(&doc, &chunks, &claims)?;
    Ok(doc)
}

fn normalize_zero(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

fn canonicalize_metric_token(token: &str) -> &str {
    match token {
        "validation" | "valid" => "val",
        "training" | "trn" => "train",
        "accuracy" => "acc",
        "perplexity" => "ppl",
        "error" => "err",
        "precision" => "prec",
        "average" => "avg",
        other => other,
    }
}

pub fn normalize_metric_name(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    let mut in_parens = false;
    for ch in raw.chars() {
        match ch {
            '(' => {
                in_parens = true;
                cleaned.push(' ');
            }
            ')' => {
                in_parens = false;
                cleaned.push(' ');
            }
            '↑' | '↓' | '%' => {
                cleaned.push(' ');
            }
            _ if !in_parens => cleaned.push(ch),
            _ => {}
        }
    }

    let lowered = cleaned.to_lowercase();
    let mut out = String::with_capacity(lowered.len());
    for token in lowered.split(|ch: char| !ch.is_alphanumeric()) {
        if token.is_empty() {
            continue;
        }
        out.push_str(canonicalize_metric_token(token));
    }
    if out.is_empty() {
        let fallback = raw.to_lowercase();
        for token in fallback.split(|ch: char| !ch.is_alphanumeric()) {
            if !token.is_empty() {
                out.push_str(canonicalize_metric_token(token));
            }
        }
    }
    out
}

fn finite_metric_value(record: &MetricRecord) -> Option<f64> {
    if record.special_value.is_some() {
        return None;
    }
    record.value_f64.filter(|val| val.is_finite())
}

fn aggregate_observed_metric(values: &[f64], goal: GuardGoal) -> Option<f64> {
    let mut iter = values.iter().copied();
    let first = iter.next()?;
    let best = match goal {
        GuardGoal::Min => iter.fold(first, f64::min),
        GuardGoal::Max => iter.fold(first, f64::max),
    };
    Some(normalize_zero(best))
}

pub fn evaluate_claim_verdict(claim: &PaperClaimRecord, metrics: &[MetricRecord]) -> ClaimVerdict {
    if !claim.expected_value.is_finite() {
        return ClaimVerdict {
            claim_id: claim.claim_id.clone(),
            table_id: claim.table_id.clone(),
            method_label: claim.method_label.clone(),
            metric_name: claim.metric_name.clone(),
            goal: claim.goal,
            expected_value: claim.expected_value,
            observed_value: None,
            delta: None,
            passed: false,
            status: PaperClaimStatus::Unverified,
        };
    }

    let target_trimmed = claim.metric_name.trim();
    let mut exact_values = Vec::new();
    for rec in metrics {
        if rec.name.trim().eq_ignore_ascii_case(target_trimmed)
            && let Some(val) = finite_metric_value(rec)
        {
            exact_values.push(val);
        }
    }

    let selected_values = if !exact_values.is_empty() {
        exact_values
    } else {
        let target_norm = normalize_metric_name(target_trimmed);
        let mut norm_values = Vec::new();
        if !target_norm.is_empty() {
            for rec in metrics {
                if normalize_metric_name(&rec.name) == target_norm
                    && let Some(val) = finite_metric_value(rec)
                {
                    norm_values.push(val);
                }
            }
        }
        norm_values
    };

    let Some(observed) = aggregate_observed_metric(&selected_values, claim.goal) else {
        return ClaimVerdict {
            claim_id: claim.claim_id.clone(),
            table_id: claim.table_id.clone(),
            method_label: claim.method_label.clone(),
            metric_name: claim.metric_name.clone(),
            goal: claim.goal,
            expected_value: claim.expected_value,
            observed_value: None,
            delta: None,
            passed: false,
            status: PaperClaimStatus::Unverified,
        };
    };

    let tol = match claim.tolerance {
        Some(t) if t.is_finite() && t >= 0.0 => t,
        _ => 0.0,
    };
    let raw_delta = observed - claim.expected_value;
    let delta = if raw_delta.is_finite() {
        Some(normalize_zero(raw_delta))
    } else {
        None
    };
    let eps = 1e-12 * claim.expected_value.abs().max(observed.abs()).max(1.0);
    let passed = match claim.goal {
        GuardGoal::Min => observed <= claim.expected_value + tol + eps,
        GuardGoal::Max => observed + eps >= claim.expected_value - tol,
    };
    let status = if passed {
        PaperClaimStatus::Verified
    } else {
        PaperClaimStatus::Failed
    };

    ClaimVerdict {
        claim_id: claim.claim_id.clone(),
        table_id: claim.table_id.clone(),
        method_label: claim.method_label.clone(),
        metric_name: claim.metric_name.clone(),
        goal: claim.goal,
        expected_value: claim.expected_value,
        observed_value: Some(observed),
        delta,
        passed,
        status,
    }
}

fn empty_paper_spec_data(mode: PaperSpecMode) -> PaperSpecData {
    PaperSpecData {
        mode,
        doc: None,
        docs: Vec::new(),
        sections: Vec::new(),
        section: None,
        tables: Vec::new(),
        claims: Vec::new(),
        verdicts: Vec::new(),
        hits: Vec::new(),
        note: None,
        artifact_ref: None,
    }
}

fn classify_local_source(source_path: &str) -> Result<PaperImportSource, CoreError> {
    let lower = source_path.trim().to_ascii_lowercase();
    if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") || lower.ends_with(".tar") {
        Ok(PaperImportSource::LocalTarGz(source_path.to_owned()))
    } else if lower.ends_with(".tex") {
        Ok(PaperImportSource::LocalTex(source_path.to_owned()))
    } else {
        Err(CoreError::InvalidInput(format!(
            "unsupported local paper source extension (expected .tex, .tar.gz, .tgz, or .tar): {source_path}"
        )))
    }
}

fn resolve_workspace_doc(
    ctx: &PaperServiceContext<'_>,
    doc_id: Option<&str>,
) -> Result<PaperDocRecord, CoreError> {
    if let Some(id) = doc_id {
        return ctx
            .store
            .get_paper_doc(ctx.workspace_id, id)?
            .ok_or_else(|| {
                CoreError::NotFound(format!(
                    "paper doc '{id}' not found in workspace {}",
                    ctx.workspace_id
                ))
            });
    }
    let docs = ctx.store.list_paper_docs(ctx.workspace_id)?;
    match docs.len() {
        0 => Err(CoreError::NotFound(format!(
            "no paper docs imported in workspace {}",
            ctx.workspace_id
        ))),
        1 => docs.into_iter().next().ok_or_else(|| {
            CoreError::NotFound(format!(
                "no paper docs imported in workspace {}",
                ctx.workspace_id
            ))
        }),
        _ => Err(CoreError::InvalidInput(
            "doc_id is required when multiple paper docs exist in workspace".to_owned(),
        )),
    }
}

fn normalize_lookup_text(input: &str) -> String {
    collapse_clean_whitespace(input).to_lowercase()
}

fn is_twelve_hex(value: &str) -> bool {
    value.len() == DOC_HASH_PREFIX_LEN && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn select_matching_section<'a>(
    chunks: &'a [PaperChunkRecord],
    requested: &str,
) -> Option<&'a PaperChunkRecord> {
    let trimmed = requested.trim();
    if let Some(found) = chunks.iter().find(|chunk| chunk.chunk_id == trimmed) {
        return Some(found);
    }
    if let Some(found) = chunks
        .iter()
        .find(|chunk| chunk.label.as_deref() == Some(trimmed))
    {
        return Some(found);
    }
    if let Some(found) = chunks.iter().find(|chunk| {
        chunk
            .label
            .as_deref()
            .is_some_and(|label| label.trim().eq_ignore_ascii_case(trimmed))
    }) {
        return Some(found);
    }
    if is_twelve_hex(trimmed)
        && let Some(found) = chunks.iter().find(|chunk| {
            chunk
                .chunk_id
                .rsplit('_')
                .next()
                .is_some_and(|suffix| suffix.eq_ignore_ascii_case(trimmed))
        })
    {
        return Some(found);
    }
    let normalized_req = normalize_lookup_text(trimmed);
    chunks
        .iter()
        .find(|chunk| normalize_lookup_text(&chunk.title) == normalized_req)
}

fn ceil_char_boundary(input: &str, mut index: usize) -> usize {
    if index >= input.len() {
        return input.len();
    }
    while index < input.len() && !input.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn build_bounded_search_excerpt(content: &str, query: &str, max_bytes: usize) -> String {
    let cleaned = collapse_clean_whitespace(content);
    if cleaned.len() <= max_bytes {
        return cleaned;
    }
    let lower_cleaned = cleaned.to_lowercase();
    let mut best_char_idx: Option<usize> = None;
    for term in query.split_whitespace() {
        let needle = term.trim_matches('"').to_lowercase();
        if needle.is_empty() {
            continue;
        }
        if let Some(pos) = lower_cleaned.find(&needle) {
            let char_idx = lower_cleaned[..pos].chars().count();
            best_char_idx = Some(match best_char_idx {
                Some(current) => current.min(char_idx),
                None => char_idx,
            });
        }
    }
    let start_byte = match best_char_idx {
        Some(char_pos) => {
            let byte_pos = cleaned
                .char_indices()
                .nth(char_pos)
                .map_or(0, |(idx, _)| idx);
            let lead = max_bytes / 4;
            ceil_char_boundary(&cleaned, byte_pos.saturating_sub(lead))
        }
        None => 0,
    };
    truncate_utf8_bytes(&cleaned[start_byte..], max_bytes)
}

fn resolve_query_limit(limit: Option<u32>, default_limit: usize) -> usize {
    limit
        .and_then(|val| usize::try_from(val).ok())
        .unwrap_or(default_limit)
        .clamp(1, MAX_PAPER_CLAIMS_PER_DOC)
}

pub async fn handle_paper_spec(
    ctx: &PaperServiceContext<'_>,
    input: &PaperSpecInput,
) -> Result<PaperSpecData, CoreError> {
    input.validate()?;
    match input.mode {
        PaperSpecMode::Import => {
            let source = match (&input.source_path, &input.arxiv_id) {
                (Some(source_path), None) => classify_local_source(source_path)?,
                (None, Some(arxiv_id)) => PaperImportSource::Arxiv(arxiv_id.clone()),
                _ => {
                    return Err(CoreError::InvalidInput(
                        "import mode requires either source_path or arxiv_id".to_owned(),
                    ));
                }
            };
            let request = PaperImportRequest {
                doc_id: input.doc_id.clone(),
                source,
                preferred_method: None,
            };
            let doc = import_paper(ctx, &request).await?;
            let section_count = ctx
                .store
                .list_paper_chunks(
                    &doc.doc_id,
                    Some(PaperChunkKind::Section),
                    MAX_SECTION_SCAN_LIMIT,
                )?
                .len();
            let table_count = ctx
                .store
                .list_paper_chunks(
                    &doc.doc_id,
                    Some(PaperChunkKind::Table),
                    MAX_SECTION_SCAN_LIMIT,
                )?
                .len();
            let equation_count = ctx
                .store
                .list_paper_chunks(
                    &doc.doc_id,
                    Some(PaperChunkKind::Equation),
                    MAX_SECTION_SCAN_LIMIT,
                )?
                .len();
            let claim_count = doc.claim_count;
            let mut data = empty_paper_spec_data(PaperSpecMode::Import);
            data.note = Some(format!(
                "imported {section_count} sections, {table_count} tables, {equation_count} equations, {claim_count} claims"
            ));
            data.doc = Some(doc);
            Ok(data)
        }
        PaperSpecMode::Sections => {
            if input.doc_id.is_none() {
                let docs = ctx.store.list_paper_docs(ctx.workspace_id)?;
                if docs.len() > 1 {
                    let mut data = empty_paper_spec_data(PaperSpecMode::Sections);
                    data.docs = docs;
                    data.note = Some(
                        "multiple paper docs imported; specify doc_id to inspect sections"
                            .to_owned(),
                    );
                    return Ok(data);
                }
            }
            let doc = resolve_workspace_doc(ctx, input.doc_id.as_deref())?;
            let limit = resolve_query_limit(input.limit, DEFAULT_PAPER_QUERY_LIMIT);
            let chunks =
                ctx.store
                    .list_paper_chunks(&doc.doc_id, Some(PaperChunkKind::Section), limit)?;
            let sections = chunks
                .into_iter()
                .map(|chunk| {
                    let cleaned = collapse_clean_whitespace(&chunk.content);
                    let excerpt = if cleaned.is_empty() {
                        None
                    } else {
                        Some(truncate_utf8_bytes(&cleaned, SECTION_INDEX_EXCERPT_BYTES))
                    };
                    PaperSectionView {
                        chunk_id: chunk.chunk_id,
                        ordinal: chunk.ordinal,
                        label: chunk.label,
                        title: chunk.title,
                        excerpt,
                        content: None,
                        source_file: chunk.source_file,
                        line_start: chunk.line_start,
                    }
                })
                .collect();
            let mut data = empty_paper_spec_data(PaperSpecMode::Sections);
            data.doc = Some(doc);
            data.sections = sections;
            Ok(data)
        }
        PaperSpecMode::Section => {
            let doc = resolve_workspace_doc(ctx, input.doc_id.as_deref())?;
            let requested = input.section_id.as_deref().ok_or_else(|| {
                CoreError::InvalidInput("section mode requires section_id".to_owned())
            })?;
            let chunks = ctx.store.list_paper_chunks(
                &doc.doc_id,
                Some(PaperChunkKind::Section),
                MAX_SECTION_SCAN_LIMIT,
            )?;
            let matched = select_matching_section(&chunks, requested).ok_or_else(|| {
                CoreError::NotFound(format!(
                    "paper section '{requested}' not found in doc '{}'",
                    doc.doc_id
                ))
            })?;
            let original_bytes = matched.content.len();
            let bounded_content = truncate_utf8_bytes(&matched.content, MAX_PAPER_SECTION_BYTES);
            let note = if original_bytes > bounded_content.len() {
                Some(format!(
                    "section truncated from {original_bytes} to {} bytes",
                    bounded_content.len()
                ))
            } else {
                None
            };
            let mut data = empty_paper_spec_data(PaperSpecMode::Section);
            data.doc = Some(doc);
            data.section = Some(PaperSectionView {
                chunk_id: matched.chunk_id.clone(),
                ordinal: matched.ordinal,
                label: matched.label.clone(),
                title: matched.title.clone(),
                excerpt: None,
                content: Some(bounded_content),
                source_file: matched.source_file.clone(),
                line_start: matched.line_start,
            });
            data.note = note;
            Ok(data)
        }
        PaperSpecMode::Tables => {
            let doc = resolve_workspace_doc(ctx, input.doc_id.as_deref())?;
            let limit = resolve_query_limit(input.limit, DEFAULT_PAPER_QUERY_LIMIT);
            let chunks =
                ctx.store
                    .list_paper_chunks(&doc.doc_id, Some(PaperChunkKind::Table), limit)?;
            let tables = chunks
                .into_iter()
                .map(|chunk| PaperTableView {
                    chunk_id: chunk.chunk_id,
                    ordinal: chunk.ordinal,
                    label: chunk.label,
                    caption: chunk.title,
                    content: truncate_utf8_bytes(&chunk.content, MAX_PAPER_SECTION_BYTES),
                    source_file: chunk.source_file,
                    line_start: chunk.line_start,
                })
                .collect();
            let mut data = empty_paper_spec_data(PaperSpecMode::Tables);
            data.doc = Some(doc);
            data.tables = tables;
            Ok(data)
        }
        PaperSpecMode::Claims => {
            let doc = resolve_workspace_doc(ctx, input.doc_id.as_deref())?;
            let limit = resolve_query_limit(input.limit, MAX_PAPER_CLAIMS_PER_DOC);
            let mut claims = ctx.store.list_paper_claims(&doc.doc_id, limit)?;
            let mut verdicts = Vec::new();
            let mut note = None;

            if let Some(exp_id) = input.exp_id.as_ref() {
                let exp = ctx.store.get_experiment(exp_id)?.ok_or_else(|| {
                    CoreError::NotFound(format!("experiment not found: {exp_id}"))
                })?;
                if &exp.workspace_id != ctx.workspace_id {
                    return Err(CoreError::NotFound(format!(
                        "experiment '{exp_id}' not found in workspace {}",
                        ctx.workspace_id
                    )));
                }
                let metrics = ctx.store.query_metrics(&MetricQuery {
                    exp_id: exp_id.clone(),
                    names: None,
                    limit: CLAIM_METRIC_SCAN_LIMIT,
                })?;
                let persist_status = exp.status.is_terminal();
                verdicts.reserve(claims.len());
                for claim in &mut claims {
                    let verdict = evaluate_claim_verdict(claim, &metrics);
                    if persist_status && verdict.observed_value.is_some() {
                        ctx.store
                            .update_paper_claim_status(&claim.claim_id, verdict.status)?;
                        claim.status = verdict.status;
                    }
                    verdicts.push(verdict);
                }
                if !persist_status {
                    note = Some(format!(
                        "experiment '{exp_id}' is non-terminal ({}); claim statuses were not persisted",
                        exp.status
                    ));
                }
            }

            let mut data = empty_paper_spec_data(PaperSpecMode::Claims);
            data.doc = Some(doc);
            data.claims = claims;
            data.verdicts = verdicts;
            data.note = note;
            Ok(data)
        }
        PaperSpecMode::Search => {
            let doc = resolve_workspace_doc(ctx, input.doc_id.as_deref())?;
            let query = input
                .query
                .as_deref()
                .ok_or_else(|| CoreError::InvalidInput("search mode requires query".to_owned()))?;
            let limit = resolve_query_limit(input.limit, DEFAULT_PAPER_SEARCH_LIMIT);
            let chunks = ctx
                .store
                .search_paper_chunks_fts(&doc.doc_id, query.trim(), limit)?;
            let hits = chunks
                .into_iter()
                .map(|chunk| PaperSearchHit {
                    chunk_id: chunk.chunk_id,
                    kind: chunk.kind,
                    ordinal: chunk.ordinal,
                    label: chunk.label,
                    title: chunk.title,
                    excerpt: build_bounded_search_excerpt(
                        &chunk.content,
                        query,
                        MAX_PAPER_CHUNK_EXCERPT_BYTES,
                    ),
                })
                .collect();
            let mut data = empty_paper_spec_data(PaperSpecMode::Search);
            data.doc = Some(doc);
            data.hits = hits;
            Ok(data)
        }
    }
}

pub async fn handle_paper_spec_envelope(
    ctx: &PaperServiceContext<'_>,
    request_id: RequestId,
    input: &PaperSpecInput,
) -> BoundedJson {
    match handle_paper_spec(ctx, input).await {
        Ok(data) => ResponseEnvelope::ok(TOOL_PAPER_SPEC, request_id, data).into_bounded_json(),
        Err(err) => {
            ResponseEnvelope::<PaperSpecData>::err(TOOL_PAPER_SPEC, request_id, err.to_structured())
                .into_bounded_json()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use siftrun_core::{
        CONFIG_SCHEMA_VERSION, CoreError, EnvelopeStatus, ErrorCode, ExecTargetSpec, ExperimentId,
        ExperimentStatus, ExperimentStore, ExtractedMetric, GuardGoal, MAX_ENVELOPE_BYTES,
        MAX_PAPER_ARCHIVE_BYTES, MAX_PAPER_CHUNK_EXCERPT_BYTES, MAX_PAPER_SECTION_BYTES,
        MetricRecord, MetricSpecialValue, NewExperiment, PaperChunkKind, PaperClaimRecord,
        PaperClaimStatus, PaperSourceKind, PaperSpecData, PaperSpecInput, PaperSpecMode, RequestId,
        ResponseEnvelope, StatusTransition, WorkspaceId, WorkspaceRecord,
    };

    use super::{
        MAX_PAPER_ARCHIVE_ENTRIES, MAX_PAPER_EXTRACTED_BYTES, PaperFetchFuture, PaperFetcher,
        PaperImportRequest, PaperImportSource, PaperServiceConfig, PaperServiceContext,
        SystemCurlPaperFetcher, build_arxiv_curl_args, compute_checked_deadline,
        evaluate_claim_verdict, extract_tolerance_from_raw_cell, handle_paper_spec,
        handle_paper_spec_envelope, import_paper, normalize_metric_name, sanitize_arxiv_cache_id,
        validate_tar_listing_output, workspace_relative_tar_path,
    };
    use crate::test_doubles::{FakeClock, InMemoryStore};

    fn run_async<F>(fut: F) -> Result<(), Box<dyn Error>>
    where
        F: std::future::Future<Output = Result<(), Box<dyn Error>>>,
    {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        rt.block_on(fut)
    }

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDirGuard {
        path: PathBuf,
        #[cfg(windows)]
        junctions: Vec<PathBuf>,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Result<Self, Box<dyn Error>> {
            let pid = std::process::id();
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let path = std::env::temp_dir()
                .join(format!("siftrun_paper_service_{label}_{pid}_{seq}_{nanos}"));
            std::fs::create_dir_all(&path)?;
            Ok(Self {
                path,
                #[cfg(windows)]
                junctions: Vec::new(),
            })
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn write_rel(&self, rel: &str, bytes: &[u8]) -> Result<PathBuf, Box<dyn Error>> {
            let full = self.path.join(rel);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&full, bytes)?;
            Ok(full)
        }

        #[cfg(windows)]
        fn register_junction(&mut self, path: PathBuf) {
            self.junctions.push(path);
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            #[cfg(windows)]
            for junction in &self.junctions {
                let _ = std::fs::remove_dir(junction);
            }
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    struct MockPaperFetcher {
        payload: Vec<u8>,
        calls: AtomicU64,
    }

    impl MockPaperFetcher {
        fn new(payload: Vec<u8>) -> Self {
            Self {
                payload,
                calls: AtomicU64::new(0),
            }
        }

        fn call_count(&self) -> u64 {
            self.calls.load(Ordering::Relaxed)
        }
    }

    impl PaperFetcher for MockPaperFetcher {
        fn fetch_arxiv_source<'a>(
            &'a self,
            _arxiv_id: &'a str,
            dest_part_path: &'a Path,
            _timeout: Duration,
            _max_bytes: usize,
        ) -> PaperFetchFuture<'a> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let bytes = self.payload.clone();
            Box::pin(async move {
                std::fs::write(dest_part_path, &bytes).map_err(|err| {
                    CoreError::StorageFailure(format!("mock write failed: {err}"))
                })?;
                Ok(())
            })
        }
    }

    struct TarEntrySpec<'a> {
        name: &'a str,
        typeflag: u8,
        linkname: &'a str,
        data: &'a [u8],
    }

    fn write_octal(buf: &mut [u8], val: u64) {
        let width = buf.len().saturating_sub(1);
        let formatted = format!("{val:0width$o}");
        let bytes = formatted.as_bytes();
        let copy_len = bytes.len().min(width);
        let start = width.saturating_sub(copy_len);
        for slot in &mut buf[..width] {
            *slot = b'0';
        }
        buf[start..start + copy_len].copy_from_slice(&bytes[bytes.len() - copy_len..]);
        if let Some(last) = buf.last_mut() {
            *last = 0;
        }
    }

    fn build_raw_tar(entries: &[TarEntrySpec<'_>]) -> Vec<u8> {
        let mut tar = Vec::new();
        for entry in entries {
            let mut header = [0u8; 512];
            let name_bytes = entry.name.as_bytes();
            let name_len = name_bytes.len().min(100);
            header[..name_len].copy_from_slice(&name_bytes[..name_len]);
            let mode = if entry.typeflag == b'5' { 0o755 } else { 0o644 };
            write_octal(&mut header[100..108], mode);
            write_octal(&mut header[108..116], 0);
            write_octal(&mut header[116..124], 0);
            let size = u64::try_from(entry.data.len()).unwrap_or(0);
            write_octal(&mut header[124..136], size);
            write_octal(&mut header[136..148], 1_704_067_200);
            for slot in &mut header[148..156] {
                *slot = b' ';
            }
            header[156] = entry.typeflag;
            let link_bytes = entry.linkname.as_bytes();
            let link_len = link_bytes.len().min(100);
            header[157..157 + link_len].copy_from_slice(&link_bytes[..link_len]);
            header[257..263].copy_from_slice(b"ustar\0");
            header[263..265].copy_from_slice(b"00");
            let checksum: u64 = header.iter().map(|&b| u64::from(b)).sum();
            let chk_str = format!("{checksum:06o}");
            header[148..154].copy_from_slice(chk_str.as_bytes());
            header[154] = 0;
            header[155] = b' ';
            tar.extend_from_slice(&header);
            tar.extend_from_slice(entry.data);
            let rem = entry.data.len() % 512;
            if rem != 0 {
                tar.resize(tar.len() + (512 - rem), 0);
            }
        }
        tar.resize(tar.len() + 1024, 0);
        tar
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xedb8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn gzip_stored(raw: &[u8]) -> Vec<u8> {
        let mut gz = Vec::with_capacity(raw.len() + 32);
        gz.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0x03]);
        if raw.is_empty() {
            gz.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
        } else {
            let chunk_size = 65_535usize;
            let mut offset = 0usize;
            while offset < raw.len() {
                let end = (offset + chunk_size).min(raw.len());
                let is_final = end == raw.len();
                let block = &raw[offset..end];
                let len_u16 = u16::try_from(block.len()).unwrap_or(u16::MAX);
                let nlen_u16 = !len_u16;
                gz.push(u8::from(is_final));
                gz.extend_from_slice(&len_u16.to_le_bytes());
                gz.extend_from_slice(&nlen_u16.to_le_bytes());
                gz.extend_from_slice(block);
                offset = end;
            }
        }
        let crc = crc32_ieee(raw);
        let isize_val = u32::try_from(raw.len() & 0xffff_ffff).unwrap_or(0);
        gz.extend_from_slice(&crc.to_le_bytes());
        gz.extend_from_slice(&isize_val.to_le_bytes());
        gz
    }

    fn build_tar_gz(entries: &[TarEntrySpec<'_>]) -> Vec<u8> {
        let raw_tar = build_raw_tar(entries);
        gzip_stored(&raw_tar)
    }

    struct BitWriter {
        buf: Vec<u8>,
        acc: u32,
        bits: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                buf: Vec::new(),
                acc: 0,
                bits: 0,
            }
        }

        fn push_bits(&mut self, value: u32, count: u8) {
            self.acc |= value << self.bits;
            self.bits += count;
            while self.bits >= 8 {
                self.buf.push((self.acc & 0xff) as u8);
                self.acc >>= 8;
                self.bits -= 8;
            }
        }

        fn push_huffman_code(&mut self, code: u16, width: u8) {
            let mut rev = 0u32;
            for bit in 0..width {
                if ((code >> (width - 1 - bit)) & 1) != 0 {
                    rev |= 1u32 << bit;
                }
            }
            self.push_bits(rev, width);
        }

        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.buf.push((self.acc & 0xff) as u8);
            }
            self.buf
        }
    }

    fn build_zero_zip_bomb_tar_gz(payload_len: usize) -> Vec<u8> {
        let mut header = [0u8; 512];
        let name = b"bomb.tex";
        header[..name.len()].copy_from_slice(name);
        write_octal(&mut header[100..108], 0o644);
        write_octal(&mut header[108..116], 0);
        write_octal(&mut header[116..124], 0);
        write_octal(
            &mut header[124..136],
            u64::try_from(payload_len).unwrap_or(0),
        );
        write_octal(&mut header[136..148], 1_704_067_200);
        for slot in &mut header[148..156] {
            *slot = b' ';
        }
        header[156] = b'0';
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        let checksum: u64 = header.iter().map(|&b| u64::from(b)).sum();
        let chk_str = format!("{checksum:06o}");
        header[148..154].copy_from_slice(chk_str.as_bytes());
        header[154] = 0;
        header[155] = b' ';

        let padded_payload = payload_len.div_ceil(512) * 512;
        let zero_tail_len = padded_payload + 1024;
        let total_uncompressed = 512 + zero_tail_len;

        let mut crc = 0xffff_ffffu32;
        for &byte in &header {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
        let zero_chunk = [0u8; 4096];
        let mut remaining_crc = zero_tail_len;
        while remaining_crc > 0 {
            let step = remaining_crc.min(zero_chunk.len());
            for &byte in &zero_chunk[..step] {
                crc ^= u32::from(byte);
                for _ in 0..8 {
                    crc = if (crc & 1) != 0 {
                        (crc >> 1) ^ 0xedb8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            remaining_crc -= step;
        }
        crc = !crc;

        let mut gz = Vec::new();
        gz.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0x03]);
        gz.push(0x00);
        gz.extend_from_slice(&(512u16).to_le_bytes());
        gz.extend_from_slice(&(!512u16).to_le_bytes());
        gz.extend_from_slice(&header);

        let mut bw = BitWriter::new();
        bw.push_bits(1, 1);
        bw.push_bits(1, 2);
        bw.push_huffman_code(0b0011_0000, 8);
        let mut rem = zero_tail_len.saturating_sub(1);
        while rem >= 258 {
            bw.push_huffman_code(0b1100_0101, 8);
            bw.push_bits(0, 5);
            rem -= 258;
        }
        for _ in 0..rem {
            bw.push_huffman_code(0b0011_0000, 8);
        }
        bw.push_huffman_code(0b000_0000, 7);
        gz.extend_from_slice(&bw.finish());

        let isize_val = u32::try_from(total_uncompressed & 0xffff_ffff).unwrap_or(0);
        gz.extend_from_slice(&crc.to_le_bytes());
        gz.extend_from_slice(&isize_val.to_le_bytes());
        gz
    }

    fn setup_workspace(
        store: &InMemoryStore,
        ws_id_str: &str,
        root: &Path,
    ) -> Result<WorkspaceId, Box<dyn Error>> {
        let ws_id = WorkspaceId::new(ws_id_str)?;
        store.ensure_workspace(&WorkspaceRecord {
            workspace_id: ws_id.clone(),
            root_path: root.to_string_lossy().into_owned(),
            config_version: CONFIG_SCHEMA_VERSION,
            created_at_ms: 1_000,
            updated_at_ms: 1_000,
        })?;
        Ok(ws_id)
    }

    fn create_experiment_with_status(
        store: &InMemoryStore,
        ws_id: &WorkspaceId,
        exp_id_str: &str,
        target_status: ExperimentStatus,
    ) -> Result<ExperimentId, Box<dyn Error>> {
        let exp_id = ExperimentId::new(exp_id_str)?;
        store.create_experiment(&NewExperiment {
            exp_id: exp_id.clone(),
            workspace_id: ws_id.clone(),
            name: format!("run_{exp_id_str}"),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 60,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 2_000,
        })?;
        if target_status != ExperimentStatus::Queued {
            store.transition_status(&StatusTransition {
                exp_id: exp_id.clone(),
                expected_from: ExperimentStatus::Queued,
                to_status: ExperimentStatus::Running,
                reason: "started".to_owned(),
                exit_code: None,
                os_pid: Some(42),
                now_ms: 2_100,
            })?;
        }
        if target_status.is_terminal() {
            store.transition_status(&StatusTransition {
                exp_id: exp_id.clone(),
                expected_from: ExperimentStatus::Running,
                to_status: target_status,
                reason: "finished".to_owned(),
                exit_code: Some(if target_status == ExperimentStatus::Succeeded {
                    0
                } else {
                    1
                }),
                os_pid: None,
                now_ms: 2_500,
            })?;
        }
        Ok(exp_id)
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

    const SAMPLE_MAIN_TEX: &str = r#"\documentclass{article}
\title{SiftNet: \textbf{Sparse} Vision Pretraining}
\begin{document}
\section{Introduction \label{sec:intro}}
We introduce SiftNet with fused attention kernels and gradient checkpointing.
\input{sections/method}
\section{Experiments \label{sec:exp}}
\begin{table}[t]
\caption{Main Validation Results \label{tab:val}}
\begin{tabular}{lcc}
\toprule
Method & Validation Loss $\downarrow$ & Top-1 Acc (\%) $\uparrow$ \\
\midrule
SiftNet & 0.250 $\pm$ 0.010 & 82.5\% \\
\bottomrule
\end{tabular}
\end{table}
\end{document}
"#;

    const SAMPLE_METHOD_TEX: &str = r#"\section{Method \label{sec:method}}
Our objective minimizes regularized cross-entropy loss with cosine warmup.
\begin{equation}
\mathcal{L}(\theta) = -\log p_\theta(y \mid x) + \lambda \|\theta\|_2^2 \label{eq:obj}
\end{equation}
"#;

    #[test]
    fn local_tex_end_to_end_all_six_modes_and_idempotent_reimport() -> Result<(), Box<dyn Error>> {
        run_async(async {
            let ws_dir = TempDirGuard::new("local_tex_e2e")?;
            ws_dir.write_rel("papers/main.tex", SAMPLE_MAIN_TEX.as_bytes())?;
            ws_dir.write_rel("papers/sections/method.tex", SAMPLE_METHOD_TEX.as_bytes())?;

            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_local_tex", ws_dir.path())?;
            let clock = FakeClock::new(10_000);
            let fetcher = MockPaperFetcher::new(Vec::new());
            let config = PaperServiceConfig::default();
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            let import_res = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Import,
                    doc_id: Some("paper_siftnet".to_owned()),
                    source_path: Some("papers/main.tex".to_owned()),
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            let imported_doc = import_res.doc.ok_or("expected imported doc")?;
            assert_eq!(imported_doc.doc_id, "paper_siftnet");
            assert_eq!(imported_doc.source_kind, PaperSourceKind::LocalTex);
            assert_eq!(
                imported_doc.title.as_deref(),
                Some("SiftNet: Sparse Vision Pretraining")
            );
            assert_eq!(imported_doc.claim_count, 2);
            assert_eq!(imported_doc.chunk_count, 5);

            let sections_res = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Sections,
                    doc_id: Some("paper_siftnet".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            assert_eq!(sections_res.sections.len(), 3);
            assert_eq!(sections_res.sections[0].title, "Introduction");
            assert_eq!(sections_res.sections[0].label.as_deref(), Some("sec:intro"));
            assert_eq!(sections_res.sections[1].title, "Method");
            assert_eq!(
                sections_res.sections[1].label.as_deref(),
                Some("sec:method")
            );
            assert_eq!(sections_res.sections[2].title, "Experiments");

            let by_chunk_id = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Section,
                    doc_id: Some("paper_siftnet".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: Some(sections_res.sections[1].chunk_id.clone()),
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            let method_sec = by_chunk_id.section.ok_or("expected method section")?;
            assert!(
                method_sec
                    .content
                    .as_deref()
                    .is_some_and(|c| c.contains("cosine warmup"))
            );

            let by_label = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Section,
                    doc_id: Some("paper_siftnet".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: Some("sec:intro".to_owned()),
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            assert_eq!(
                by_label.section.map(|s| s.title),
                Some("Introduction".to_owned())
            );

            let by_title = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Section,
                    doc_id: Some("paper_siftnet".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: Some("  experiments ".to_owned()),
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            assert_eq!(
                by_title.section.map(|s| s.title),
                Some("Experiments".to_owned())
            );

            let tables_res = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Tables,
                    doc_id: Some("paper_siftnet".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            assert_eq!(tables_res.tables.len(), 1);
            assert_eq!(tables_res.tables[0].label.as_deref(), Some("tab:val"));
            assert!(tables_res.tables[0].content.contains("SiftNet"));

            let search_res = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Search,
                    doc_id: Some("paper_siftnet".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: Some("cosine warmup".to_owned()),
                    limit: Some(5),
                    exp_id: None,
                },
            )
            .await?;
            assert!(!search_res.hits.is_empty());
            assert!(
                search_res
                    .hits
                    .iter()
                    .all(|h| h.excerpt.len() <= MAX_PAPER_CHUNK_EXCERPT_BYTES)
            );
            assert!(search_res.hits[0].excerpt.contains("cosine warmup"));

            let claims_only = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Claims,
                    doc_id: Some("paper_siftnet".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            assert_eq!(claims_only.claims.len(), 2);
            assert!(claims_only.verdicts.is_empty());
            assert!(
                claims_only
                    .claims
                    .iter()
                    .all(|c| c.status == PaperClaimStatus::Unverified)
            );

            clock.advance(500);
            ws_dir.write_rel(
                "papers/main.tex",
                r#"\documentclass{article}
\title{SiftNet v2}
\begin{document}
\section{Overview}
Updated body text.
\end{document}
"#
                .as_bytes(),
            )?;
            let reimport = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Import,
                    doc_id: Some("paper_siftnet".to_owned()),
                    source_path: Some("papers/main.tex".to_owned()),
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            let updated_doc = reimport.doc.ok_or("expected updated doc")?;
            assert_eq!(updated_doc.title.as_deref(), Some("SiftNet v2"));
            assert_eq!(updated_doc.chunk_count, 1);
            assert_eq!(updated_doc.claim_count, 0);
            assert_eq!(updated_doc.imported_at_ms, 10_500);
            assert_eq!(store.list_paper_chunks("paper_siftnet", None, 20)?.len(), 1);
            assert!(store.list_paper_claims("paper_siftnet", 20)?.is_empty());
            Ok(())
        })
    }

    #[test]
    fn local_tar_gz_safe_extraction_deterministic_main_tex_and_missing_tar()
    -> Result<(), Box<dyn Error>> {
        run_async(async {
            let ws_dir = TempDirGuard::new("tar_gz_safe")?;
            let helper_tex =
                b"\\section{Helper}\nLarge helper text without documentclass. ".repeat(20);
            let main_a = b"\\documentclass{article}\n\\title{Paper A}\n\\begin{document}\n\\section{Intro}\nShort.\n\\end{document}\n";
            let main_b = b"\\documentclass{article}\n\\title{Paper B Winner}\n\\begin{document}\n\\section{Intro}\nLonger main tex content wins tie break.\n\\input{sub/inc}\n\\end{document}\n";
            let inc_tex = b"\\section{Appendix}\nIncluded text.\n";
            let archive_bytes = build_tar_gz(&[
                TarEntrySpec {
                    name: "zz_helper.tex",
                    typeflag: b'0',
                    linkname: "",
                    data: &helper_tex,
                },
                TarEntrySpec {
                    name: "a_main.tex",
                    typeflag: b'0',
                    linkname: "",
                    data: main_a,
                },
                TarEntrySpec {
                    name: "b_main.tex",
                    typeflag: b'0',
                    linkname: "",
                    data: main_b,
                },
                TarEntrySpec {
                    name: "sub/",
                    typeflag: b'5',
                    linkname: "",
                    data: b"",
                },
                TarEntrySpec {
                    name: "sub/inc.tex",
                    typeflag: b'0',
                    linkname: "",
                    data: inc_tex,
                },
            ]);
            ws_dir.write_rel("archives/paper.tar.gz", &archive_bytes)?;

            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_tar_safe", ws_dir.path())?;
            let clock = FakeClock::new(20_000);
            let fetcher = MockPaperFetcher::new(Vec::new());
            let config = PaperServiceConfig::default();
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            let doc = import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: Some("tar_doc_01".to_owned()),
                    source: PaperImportSource::LocalTarGz("archives/paper.tar.gz".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;
            assert_eq!(doc.source_kind, PaperSourceKind::LocalTarGz);
            assert_eq!(doc.title.as_deref(), Some("Paper B Winner"));
            let sections =
                store.list_paper_chunks("tar_doc_01", Some(PaperChunkKind::Section), 10)?;
            assert_eq!(sections.len(), 2);
            assert_eq!(sections[0].title, "Intro");
            assert_eq!(sections[1].title, "Appendix");

            let missing_tar_cfg = PaperServiceConfig {
                tar_bin: "siftrun_nonexistent_tar_binary_xyz".to_owned(),
                ..PaperServiceConfig::default()
            };
            let missing_ctx = PaperServiceContext {
                config: &missing_tar_cfg,
                ..ctx
            };
            let missing_err = import_paper(
                &missing_ctx,
                &PaperImportRequest {
                    doc_id: Some("tar_doc_missing".to_owned()),
                    source: PaperImportSource::LocalTarGz("archives/paper.tar.gz".to_owned()),
                    preferred_method: None,
                },
            )
            .await
            .err()
            .ok_or("expected missing tar binary failure")?;
            assert_eq!(missing_err.code(), ErrorCode::ExecutionFailure);
            assert!(
                missing_err
                    .to_string()
                    .contains("unavailable: tar_not_found")
            );
            Ok(())
        })
    }

    #[test]
    fn malicious_tar_gz_archives_are_rejected_before_extraction() -> Result<(), Box<dyn Error>> {
        run_async(async {
            let ws_dir = TempDirGuard::new("tar_malicious")?;
            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_tar_malicious", ws_dir.path())?;
            let clock = FakeClock::new(30_000);
            let fetcher = MockPaperFetcher::new(Vec::new());
            let config = PaperServiceConfig::default();
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            let cases: Vec<(&str, Vec<u8>)> = vec![
                (
                    "parent_escape",
                    build_tar_gz(&[TarEntrySpec {
                        name: "../escape.tex",
                        typeflag: b'0',
                        linkname: "",
                        data: b"evil",
                    }]),
                ),
                (
                    "abs_unix",
                    build_tar_gz(&[TarEntrySpec {
                        name: "/etc/passwd",
                        typeflag: b'0',
                        linkname: "",
                        data: b"evil",
                    }]),
                ),
                (
                    "win_drive",
                    build_tar_gz(&[TarEntrySpec {
                        name: r"C:\evil.tex",
                        typeflag: b'0',
                        linkname: "",
                        data: b"evil",
                    }]),
                ),
                (
                    "symlink_member",
                    build_tar_gz(&[TarEntrySpec {
                        name: "link.tex",
                        typeflag: b'2',
                        linkname: "../secret.tex",
                        data: b"",
                    }]),
                ),
                (
                    "hardlink_member",
                    build_tar_gz(&[
                        TarEntrySpec {
                            name: "main.tex",
                            typeflag: b'0',
                            linkname: "",
                            data: b"ok",
                        },
                        TarEntrySpec {
                            name: "hard.tex",
                            typeflag: b'1',
                            linkname: "main.tex",
                            data: b"",
                        },
                    ]),
                ),
                (
                    "zip_bomb",
                    build_zero_zip_bomb_tar_gz(usize::try_from(MAX_PAPER_EXTRACTED_BYTES)? + 1024),
                ),
            ];

            for (name, bytes) in cases {
                let rel = format!("bad/{name}.tar.gz");
                ws_dir.write_rel(&rel, &bytes)?;
                let doc_id = format!("doc_{name}");
                let result = import_paper(
                    &ctx,
                    &PaperImportRequest {
                        doc_id: Some(doc_id.clone()),
                        source: PaperImportSource::LocalTarGz(rel),
                        preferred_method: None,
                    },
                )
                .await;
                assert!(
                    result.is_err(),
                    "expected malicious archive '{name}' to be rejected"
                );
                let extract_dir = ws_dir
                    .path()
                    .join(".siftrun")
                    .join("papers")
                    .join(&doc_id)
                    .join("src");
                assert!(
                    !extract_dir.exists(),
                    "malicious archive '{name}' must be rejected BEFORE creating extract dir"
                );
            }

            let mut many_entries = Vec::with_capacity(MAX_PAPER_ARCHIVE_ENTRIES + 1);
            let names: Vec<String> = (0..=MAX_PAPER_ARCHIVE_ENTRIES)
                .map(|i| format!("f{i:04}.tex"))
                .collect();
            for n in &names {
                many_entries.push(TarEntrySpec {
                    name: n.as_str(),
                    typeflag: b'0',
                    linkname: "",
                    data: b"x",
                });
            }
            let many_bytes = build_tar_gz(&many_entries);
            ws_dir.write_rel("bad/too_many.tar.gz", &many_bytes)?;
            let many_err = import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: Some("doc_too_many".to_owned()),
                    source: PaperImportSource::LocalTarGz("bad/too_many.tar.gz".to_owned()),
                    preferred_method: None,
                },
            )
            .await
            .err()
            .ok_or("expected >2048 entries archive rejection")?;
            assert_eq!(many_err.code(), ErrorCode::InvalidInput);

            let gnu_listing = concat!(
                "drwxr-xr-x runner/docker 0 2024-01-02 12:34 dir/\n",
                "-rw-r--r-- runner/docker 128 2024-01-02 12:34:56 dir/with spaces.tex\n",
            );
            let parsed_gnu = validate_tar_listing_output(gnu_listing.as_bytes(), false)?;
            assert_eq!(parsed_gnu.len(), 2);
            assert_eq!(parsed_gnu[1].path, "dir/with spaces.tex");
            assert_eq!(parsed_gnu[1].size_bytes, 128);

            let bad_lines = [
                "lrwxrwxrwx 0/0 0 2024-01-02 12:34 a -> b\n",
                "hrw-r--r-- 0/0 0 2024-01-02 12:34 a link to b\n",
                "crw-r--r-- 0/0 1, 3 2024-01-02 12:34 devnull\n",
                "brw-r--r-- 0/0 8, 0 2024-01-02 12:34 sda\n",
                "prw-r--r-- 0/0 0 2024-01-02 12:34 myfifo\n",
                "-rw-r--r-- 0/0 10 2024-01-02 12:34 foo->bar.tex\n",
                "-rw-r--r-- 0/0 10 2024-01-02 12:34 sub/../evil.tex\n",
                "-rw-r--r-- 0/0 10 2024-01-02 12:34 /etc/shadow\n",
                "-rw-r--r-- 0/0 10 2024-01-02 12:34 C:\\evil.tex\n",
                "-rw-r--r-- 0/0 10 2024-01-02 12:34 evil\x07.tex\n",
            ];
            for bad in bad_lines {
                assert!(
                    validate_tar_listing_output(bad.as_bytes(), false).is_err(),
                    "expected tar listing rejection for: {bad:?}"
                );
            }
            assert!(validate_tar_listing_output(gnu_listing.as_bytes(), true).is_err());
            Ok(())
        })
    }

    #[test]
    fn arxiv_cached_fetch_format_detection_slash_id_and_missing_curl() -> Result<(), Box<dyn Error>>
    {
        run_async(async {
            let ws_dir = TempDirGuard::new("arxiv_flow")?;
            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_arxiv", ws_dir.path())?;
            let clock = FakeClock::new(40_000);
            let config = PaperServiceConfig::default();

            let tgz_payload = build_tar_gz(&[
                TarEntrySpec {
                    name: "main.tex",
                    typeflag: b'0',
                    linkname: "",
                    data: SAMPLE_MAIN_TEX.as_bytes(),
                },
                TarEntrySpec {
                    name: "sections/",
                    typeflag: b'5',
                    linkname: "",
                    data: b"",
                },
                TarEntrySpec {
                    name: "sections/method.tex",
                    typeflag: b'0',
                    linkname: "",
                    data: SAMPLE_METHOD_TEX.as_bytes(),
                },
            ]);
            let fetcher = MockPaperFetcher::new(tgz_payload);
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            let first = import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: None,
                    source: PaperImportSource::Arxiv("2401.12345v2".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;
            assert_eq!(first.doc_id, "2401.12345v2");
            assert_eq!(first.source_kind, PaperSourceKind::Arxiv);
            assert_eq!(fetcher.call_count(), 1);

            let second = import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: None,
                    source: PaperImportSource::Arxiv("2401.12345v2".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;
            assert_eq!(second.doc_id, "2401.12345v2");
            assert_eq!(fetcher.call_count(), 1);

            let raw_tex_fetcher = MockPaperFetcher::new(
                br#"\documentclass{article}
\title{Raw Single File Arxiv}
\begin{document}
\section{Intro}
Direct raw LaTeX without gzip wrapper.
\end{document}
"#
                .to_vec(),
            );
            let raw_ctx = PaperServiceContext {
                fetcher: &raw_tex_fetcher,
                ..ctx
            };
            let raw_doc = import_paper(
                &raw_ctx,
                &PaperImportRequest {
                    doc_id: None,
                    source: PaperImportSource::Arxiv("2402.54321".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;
            assert_eq!(raw_doc.title.as_deref(), Some("Raw Single File Arxiv"));
            assert_eq!(raw_tex_fetcher.call_count(), 1);

            let plain_tar_fetcher = MockPaperFetcher::new(build_raw_tar(&[TarEntrySpec {
            name: "paper.tex",
            typeflag: b'0',
            linkname: "",
            data: b"\\documentclass{article}\\title{Plain Tar Paper}\\begin{document}\\section{S1}Body\\end{document}",
        }]));
            let plain_ctx = PaperServiceContext {
                fetcher: &plain_tar_fetcher,
                ..ctx
            };
            let plain_doc = import_paper(
                &plain_ctx,
                &PaperImportRequest {
                    doc_id: None,
                    source: PaperImportSource::Arxiv("2403.11111".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;
            assert_eq!(plain_doc.title.as_deref(), Some("Plain Tar Paper"));

            let slash_err = import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: None,
                    source: PaperImportSource::Arxiv("hep-th/9901001".to_owned()),
                    preferred_method: None,
                },
            )
            .await
            .err()
            .ok_or("expected hep-th/9901001 validation rejection")?;
            assert_eq!(slash_err.code(), ErrorCode::PathTraversalDenied);

            let safe_old = sanitize_arxiv_cache_id("hep-th/9901001");
            let safe_underscore = sanitize_arxiv_cache_id("hep-th_9901001");
            let safe_encoded_literal = sanitize_arxiv_cache_id("hep-th_2f9901001");
            assert!(!safe_old.contains('/'));
            assert!(!safe_old.contains('\\'));
            assert!(!safe_old.contains(".."));
            assert_ne!(safe_old, safe_underscore);
            assert_ne!(safe_old, safe_encoded_literal);
            assert_eq!(sanitize_arxiv_cache_id("2401.12345v2"), "2401.12345v2");

            let oversized_fetcher = MockPaperFetcher::new(vec![b'A'; MAX_PAPER_ARCHIVE_BYTES + 1]);
            let oversized_ctx = PaperServiceContext {
                fetcher: &oversized_fetcher,
                ..ctx
            };
            let oversized_err = import_paper(
                &oversized_ctx,
                &PaperImportRequest {
                    doc_id: None,
                    source: PaperImportSource::Arxiv("2404.99999".to_owned()),
                    preferred_method: None,
                },
            )
            .await
            .err()
            .ok_or("expected oversized download rejection")?;
            assert_eq!(oversized_err.code(), ErrorCode::InvalidInput);
            let oversized_cache = ws_dir
                .path()
                .join(".siftrun")
                .join("papers")
                .join("arxiv")
                .join("2404.99999")
                .join("source.tar.gz");
            assert!(!oversized_cache.exists());

            let missing_curl =
                SystemCurlPaperFetcher::with_binary("siftrun_nonexistent_curl_binary_xyz");
            let missing_curl_ctx = PaperServiceContext {
                fetcher: &missing_curl,
                ..ctx
            };
            let curl_err = import_paper(
                &missing_curl_ctx,
                &PaperImportRequest {
                    doc_id: None,
                    source: PaperImportSource::Arxiv("2405.88888".to_owned()),
                    preferred_method: None,
                },
            )
            .await
            .err()
            .ok_or("expected missing curl failure")?;
            assert_eq!(curl_err.code(), ErrorCode::ExecutionFailure);
            assert!(curl_err.to_string().contains("unavailable: curl_not_found"));

            let pdf_fetcher = MockPaperFetcher::new(b"%PDF-1.5\nbinary payload".to_vec());
            let pdf_ctx = PaperServiceContext {
                fetcher: &pdf_fetcher,
                ..ctx
            };
            let pdf_err = import_paper(
                &pdf_ctx,
                &PaperImportRequest {
                    doc_id: None,
                    source: PaperImportSource::Arxiv("2406.77777".to_owned()),
                    preferred_method: None,
                },
            )
            .await
            .err()
            .ok_or("expected PDF binary rejection")?;
            assert_eq!(pdf_err.code(), ErrorCode::InvalidInput);
            Ok(())
        })
    }

    #[test]
    fn claim_verdict_comparator_goals_tolerance_normalization_nan_and_terminal_guard()
    -> Result<(), Box<dyn Error>> {
        run_async(async {
            assert_eq!(normalize_metric_name("val_loss"), "valloss");
            assert_eq!(normalize_metric_name("val-loss"), "valloss");
            assert_eq!(normalize_metric_name("Validation Loss"), "valloss");
            assert_eq!(normalize_metric_name("Validation Accuracy (%) ↑"), "valacc");
            assert_eq!(normalize_metric_name("val_acc"), "valacc");

            let ws_dir = TempDirGuard::new("claims_verdict")?;
            ws_dir.write_rel(
                "paper.tex",
                r#"\documentclass{article}
\begin{document}
\section{Results}
\begin{table}[t]
\caption{Benchmarks}
\begin{tabular}{lcc}
\toprule
Method & Validation Loss $\downarrow$ & Validation Accuracy $\uparrow$ \\
\midrule
Ours & 0.250 $\pm$ 0.010 & 90.0 \\
\bottomrule
\end{tabular}
\end{table}
\end{document}
"#
                .as_bytes(),
            )?;

            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_claims", ws_dir.path())?;
            let clock = FakeClock::new(50_000);
            let fetcher = MockPaperFetcher::new(Vec::new());
            let config = PaperServiceConfig::default();
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: Some("doc_claims".to_owned()),
                    source: PaperImportSource::LocalTex("paper.tex".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;

            let running_exp = create_experiment_with_status(
                &store,
                &ws_id,
                "exp_running",
                ExperimentStatus::Running,
            )?;
            store.record_metrics(
                &running_exp,
                1,
                50_100,
                &[
                    ExtractedMetric::from_f64("val_loss", Some(1), None, f64::NAN, None, false),
                    ExtractedMetric::from_f64(
                        "val_loss",
                        Some(2),
                        None,
                        f64::INFINITY,
                        None,
                        false,
                    ),
                    ExtractedMetric::from_f64("val_loss", Some(3), None, 0.258, None, false),
                    ExtractedMetric::from_f64("val-acc", Some(3), None, 89.0, None, false),
                ],
            )?;

            let running_res = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Claims,
                    doc_id: Some("doc_claims".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: Some(running_exp),
                },
            )
            .await?;
            assert_eq!(running_res.verdicts.len(), 2);
            assert!(
                running_res
                    .note
                    .as_deref()
                    .is_some_and(|n| n.contains("non-terminal"))
            );
            let db_after_running = store.list_paper_claims("doc_claims", 10)?;
            assert!(
                db_after_running
                    .iter()
                    .all(|c| c.status == PaperClaimStatus::Unverified)
            );

            let done_exp = create_experiment_with_status(
                &store,
                &ws_id,
                "exp_done",
                ExperimentStatus::Succeeded,
            )?;
            store.record_metrics(
                &done_exp,
                1,
                50_200,
                &[
                    ExtractedMetric::from_f64(
                        "val_loss",
                        Some(1),
                        None,
                        f64::NEG_INFINITY,
                        None,
                        false,
                    ),
                    ExtractedMetric::from_f64("val_loss", Some(2), None, 0.320, None, false),
                    ExtractedMetric::from_f64("val_loss", Some(3), None, 0.260, None, false),
                    ExtractedMetric::from_f64("val-acc", Some(2), None, 88.5, None, false),
                    ExtractedMetric::from_f64("val-acc", Some(3), None, 89.9, None, false),
                ],
            )?;

            let done_res = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Claims,
                    doc_id: Some("doc_claims".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: Some(done_exp),
                },
            )
            .await?;
            let loss_verdict = done_res
                .verdicts
                .iter()
                .find(|v| v.goal == GuardGoal::Min)
                .ok_or("expected min verdict")?;
            assert!(loss_verdict.passed);
            assert_eq!(loss_verdict.status, PaperClaimStatus::Verified);
            assert_eq!(loss_verdict.observed_value, Some(0.260));

            let acc_verdict = done_res
                .verdicts
                .iter()
                .find(|v| v.goal == GuardGoal::Max)
                .ok_or("expected max verdict")?;
            assert!(!acc_verdict.passed);
            assert_eq!(acc_verdict.status, PaperClaimStatus::Failed);
            assert_eq!(acc_verdict.observed_value, Some(89.9));

            let db_after_done = store.list_paper_claims("doc_claims", 10)?;
            let loss_db = db_after_done
                .iter()
                .find(|c| c.goal == GuardGoal::Min)
                .ok_or("expected min db claim")?;
            let acc_db = db_after_done
                .iter()
                .find(|c| c.goal == GuardGoal::Max)
                .ok_or("expected max db claim")?;
            assert_eq!(loss_db.status, PaperClaimStatus::Verified);
            assert_eq!(acc_db.status, PaperClaimStatus::Failed);

            let exp_id = ExperimentId::new("exp_unit")?;
            let neg_tol_claim = PaperClaimRecord {
                claim_id: "c_neg".to_owned(),
                doc_id: "d".to_owned(),
                table_id: "t".to_owned(),
                method_label: "M".to_owned(),
                metric_name: "acc".to_owned(),
                goal: GuardGoal::Max,
                expected_value: 0.90,
                tolerance: Some(-0.50),
                unit: None,
                dataset: None,
                status: PaperClaimStatus::Unverified,
            };
            let nan_tol_claim = PaperClaimRecord {
                tolerance: Some(f64::NAN),
                ..neg_tol_claim.clone()
            };
            let metrics = vec![
                MetricRecord {
                    metric_id: 1,
                    exp_id: exp_id.clone(),
                    name: "acc".to_owned(),
                    step: Some(1),
                    epoch: None,
                    value_f64: None,
                    special_value: Some(MetricSpecialValue::Nan),
                    unit: None,
                    is_anomaly: true,
                    source_seq: 1,
                    recorded_at_ms: 1,
                },
                MetricRecord {
                    metric_id: 2,
                    exp_id,
                    name: "acc".to_owned(),
                    step: Some(2),
                    epoch: None,
                    value_f64: Some(0.90),
                    special_value: None,
                    unit: None,
                    is_anomaly: false,
                    source_seq: 2,
                    recorded_at_ms: 2,
                },
            ];
            let v_neg = evaluate_claim_verdict(&neg_tol_claim, &metrics);
            assert!(v_neg.passed);
            assert_eq!(v_neg.status, PaperClaimStatus::Verified);
            let v_nan = evaluate_claim_verdict(&nan_tol_claim, &metrics);
            assert!(v_nan.passed);
            assert_eq!(v_nan.status, PaperClaimStatus::Verified);

            let queued_exp = create_experiment_with_status(
                &store,
                &ws_id,
                "exp_queued",
                ExperimentStatus::Queued,
            )?;
            let queued_res = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Claims,
                    doc_id: Some("doc_claims".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: Some(queued_exp),
                },
            )
            .await?;
            assert!(
                queued_res
                    .note
                    .as_deref()
                    .is_some_and(|n| n.contains("non-terminal"))
            );

            let min_fail_claim = PaperClaimRecord {
                claim_id: "c_min_fail".to_owned(),
                doc_id: "d".to_owned(),
                table_id: "t".to_owned(),
                method_label: "M".to_owned(),
                metric_name: "Validation Loss".to_owned(),
                goal: GuardGoal::Min,
                expected_value: 0.250,
                tolerance: Some(0.010),
                unit: None,
                dataset: None,
                status: PaperClaimStatus::Unverified,
            };
            let fail_metrics = vec![MetricRecord {
                metric_id: 10,
                exp_id: ExperimentId::new("exp_min_fail")?,
                name: "val_loss".to_owned(),
                step: Some(1),
                epoch: None,
                value_f64: Some(0.270),
                special_value: None,
                unit: None,
                is_anomaly: false,
                source_seq: 1,
                recorded_at_ms: 1,
            }];
            let min_fail_verdict = evaluate_claim_verdict(&min_fail_claim, &fail_metrics);
            assert!(!min_fail_verdict.passed);
            assert_eq!(min_fail_verdict.status, PaperClaimStatus::Failed);
            assert_eq!(min_fail_verdict.observed_value, Some(0.270));
            assert!(
                min_fail_verdict
                    .delta
                    .is_some_and(|d| (d - 0.020).abs() < 1e-9)
            );

            let max_pass_claim = PaperClaimRecord {
                claim_id: "c_max_pass".to_owned(),
                doc_id: "d".to_owned(),
                table_id: "t".to_owned(),
                method_label: "M".to_owned(),
                metric_name: "Top-1 Accuracy (%) ↑".to_owned(),
                goal: GuardGoal::Max,
                expected_value: 82.5,
                tolerance: Some(0.4),
                unit: Some("%".to_owned()),
                dataset: None,
                status: PaperClaimStatus::Unverified,
            };
            let pass_metrics = vec![MetricRecord {
                metric_id: 11,
                exp_id: ExperimentId::new("exp_max_pass")?,
                name: "top_1_acc".to_owned(),
                step: Some(1),
                epoch: None,
                value_f64: Some(82.1),
                special_value: None,
                unit: None,
                is_anomaly: false,
                source_seq: 1,
                recorded_at_ms: 1,
            }];
            let max_pass_verdict = evaluate_claim_verdict(&max_pass_claim, &pass_metrics);
            assert!(max_pass_verdict.passed);
            assert_eq!(max_pass_verdict.status, PaperClaimStatus::Verified);

            let only_nan_metrics = vec![MetricRecord {
                metric_id: 12,
                exp_id: ExperimentId::new("exp_nan_only")?,
                name: "val_loss".to_owned(),
                step: Some(1),
                epoch: None,
                value_f64: None,
                special_value: Some(MetricSpecialValue::Nan),
                unit: None,
                is_anomaly: true,
                source_seq: 1,
                recorded_at_ms: 1,
            }];
            let unverified_verdict = evaluate_claim_verdict(&min_fail_claim, &only_nan_metrics);
            assert!(!unverified_verdict.passed);
            assert_eq!(unverified_verdict.status, PaperClaimStatus::Unverified);
            assert_eq!(unverified_verdict.observed_value, None);
            assert_eq!(unverified_verdict.delta, None);
            Ok(())
        })
    }

    #[test]
    fn cross_workspace_doc_and_exp_isolation_blocks_idor() -> Result<(), Box<dyn Error>> {
        run_async(async {
            let ws_a_dir = TempDirGuard::new("ws_iso_a")?;
            let ws_b_dir = TempDirGuard::new("ws_iso_b")?;
            ws_a_dir.write_rel("paper_a.tex", SAMPLE_MAIN_TEX.as_bytes())?;
            ws_a_dir.write_rel("sections/method.tex", SAMPLE_METHOD_TEX.as_bytes())?;

            let store = InMemoryStore::new();
            let ws_a = setup_workspace(&store, "ws_alpha", ws_a_dir.path())?;
            let ws_b = setup_workspace(&store, "ws_beta", ws_b_dir.path())?;
            let exp_b = create_experiment_with_status(
                &store,
                &ws_b,
                "exp_beta_only",
                ExperimentStatus::Succeeded,
            )?;
            let clock = FakeClock::new(60_000);
            let fetcher = MockPaperFetcher::new(Vec::new());
            let config = PaperServiceConfig::default();

            let ctx_a = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_a,
                workspace_root: ws_a_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };
            let ctx_b = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_b,
                workspace_root: ws_b_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            import_paper(
                &ctx_a,
                &PaperImportRequest {
                    doc_id: Some("doc_alpha".to_owned()),
                    source: PaperImportSource::LocalTex("paper_a.tex".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;

            for mode in [
                PaperSpecMode::Sections,
                PaperSpecMode::Tables,
                PaperSpecMode::Claims,
            ] {
                let err = handle_paper_spec(
                    &ctx_b,
                    &PaperSpecInput {
                        mode,
                        doc_id: Some("doc_alpha".to_owned()),
                        source_path: None,
                        arxiv_id: None,
                        section_id: None,
                        query: None,
                        limit: None,
                        exp_id: None,
                    },
                )
                .await
                .err()
                .ok_or("expected cross-workspace doc rejection")?;
                assert_eq!(err.code(), ErrorCode::NotFound);
            }

            let cross_search = handle_paper_spec(
                &ctx_b,
                &PaperSpecInput {
                    mode: PaperSpecMode::Search,
                    doc_id: Some("doc_alpha".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: Some("SiftNet".to_owned()),
                    limit: None,
                    exp_id: None,
                },
            )
            .await
            .err()
            .ok_or("expected cross-workspace search rejection")?;
            assert_eq!(cross_search.code(), ErrorCode::NotFound);

            let cross_exp = handle_paper_spec(
                &ctx_a,
                &PaperSpecInput {
                    mode: PaperSpecMode::Claims,
                    doc_id: Some("doc_alpha".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: Some(exp_b),
                },
            )
            .await
            .err()
            .ok_or("expected cross-workspace exp_id rejection")?;
            assert_eq!(cross_exp.code(), ErrorCode::NotFound);
            Ok(())
        })
    }

    #[cfg(windows)]
    #[test]
    fn windows_ntfs_junction_blocked_for_local_tex_and_cache_dirs() -> Result<(), Box<dyn Error>> {
        run_async(async {
            let mut ws_dir = TempDirGuard::new("win_junction_ws")?;
            let outside = TempDirGuard::new("win_junction_outside")?;
            outside.write_rel("secret.tex", b"\\section{Secret}\nLeaked\n")?;

            let junction_path = ws_dir.path().join("linked_papers");
            create_ntfs_junction(&junction_path, outside.path())?;
            ws_dir.register_junction(junction_path);

            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_win_junc", ws_dir.path())?;
            let clock = FakeClock::new(70_000);
            let fetcher = MockPaperFetcher::new(b"\\section{Hi}".to_vec());
            let config = PaperServiceConfig::default();
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            let tex_err = import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: Some("junc_tex".to_owned()),
                    source: PaperImportSource::LocalTex("linked_papers/secret.tex".to_owned()),
                    preferred_method: None,
                },
            )
            .await
            .err()
            .ok_or("expected NTFS junction rejection for LocalTex")?;
            assert_eq!(tex_err.code(), ErrorCode::PathTraversalDenied);

            let mut ws_cache_junc = TempDirGuard::new("win_cache_junc")?;
            let cache_outside = TempDirGuard::new("win_cache_outside")?;
            let siftrun_junc = ws_cache_junc.path().join(".siftrun");
            create_ntfs_junction(&siftrun_junc, cache_outside.path())?;
            ws_cache_junc.register_junction(siftrun_junc);

            let ws_id2 = setup_workspace(&store, "ws_win_junc2", ws_cache_junc.path())?;
            let ctx2 = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id2,
                workspace_root: ws_cache_junc.path(),
                fetcher: &fetcher,
                config: &config,
            };
            let arxiv_err = import_paper(
                &ctx2,
                &PaperImportRequest {
                    doc_id: None,
                    source: PaperImportSource::Arxiv("2401.12345".to_owned()),
                    preferred_method: None,
                },
            )
            .await
            .err()
            .ok_or("expected NTFS junction rejection on .siftrun cache dir")?;
            assert_eq!(arxiv_err.code(), ErrorCode::PathTraversalDenied);
            assert_eq!(fetcher.call_count(), 0);
            Ok(())
        })
    }

    #[cfg(unix)]
    #[test]
    fn unix_symlink_blocked_for_local_tex_and_cache_dirs() -> Result<(), Box<dyn Error>> {
        run_async(async {
            use std::os::unix::fs::symlink;

            let ws_dir = TempDirGuard::new("unix_sym_ws")?;
            let outside = TempDirGuard::new("unix_sym_outside")?;
            outside.write_rel("secret.tex", b"\\section{Secret}\nLeaked\n")?;
            symlink(
                outside.path().join("secret.tex"),
                ws_dir.path().join("link.tex"),
            )?;

            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_unix_sym", ws_dir.path())?;
            let clock = FakeClock::new(71_000);
            let fetcher = MockPaperFetcher::new(b"\\section{Hi}".to_vec());
            let config = PaperServiceConfig::default();
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            let tex_err = import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: Some("sym_tex".to_owned()),
                    source: PaperImportSource::LocalTex("link.tex".to_owned()),
                    preferred_method: None,
                },
            )
            .await
            .err()
            .ok_or("expected Unix symlink rejection for LocalTex")?;
            assert_eq!(tex_err.code(), ErrorCode::PathTraversalDenied);

            symlink(outside.path(), ws_dir.path().join(".siftrun"))?;
            let arxiv_err = import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: None,
                    source: PaperImportSource::Arxiv("2401.12345".to_owned()),
                    preferred_method: None,
                },
            )
            .await
            .err()
            .ok_or("expected Unix symlink rejection on .siftrun")?;
            assert_eq!(arxiv_err.code(), ErrorCode::PathTraversalDenied);
            assert_eq!(fetcher.call_count(), 0);
            Ok(())
        })
    }

    #[test]
    fn duration_max_timeout_safety_and_4096_byte_envelope_guarantee() -> Result<(), Box<dyn Error>>
    {
        run_async(async {
            let (clamped, _deadline) = compute_checked_deadline(Duration::MAX, 60);
            assert!(clamped <= Duration::from_secs(siftrun_core::MAX_TIMEOUT_SECS));
            let (zero_clamped, _deadline2) = compute_checked_deadline(Duration::ZERO, 60);
            assert_eq!(zero_clamped, Duration::from_secs(60));

            let ws_dir = TempDirGuard::new("envelope_4096")?;
            let mut huge_tex =
                String::from("\\documentclass{article}\n\\title{Huge Paper}\n\\begin{document}\n");
            for i in 0..45usize {
                huge_tex.push_str(&format!(
                    "\\section{{Section {i} Detailed Analysis}}\n{} \u{6c49}\u{5b57}\n",
                    "Gradient checkpointing detail ".repeat(8)
                ));
            }
            huge_tex.push_str("\\section{Long Body \\label{sec:long}}\n");
            for _ in 0..300 {
                huge_tex.push_str("\u{6c49}\u{5b57}abcdefghij ");
            }
            huge_tex.push_str("\n\\begin{table}[t]\n\\caption{Large Multi Metric Table}\n\\begin{tabular}{lccc}\n\\toprule\nMethod & Loss $\\downarrow$ & Acc $\\uparrow$ & PPL $\\downarrow$ \\\\\n\\midrule\n");
            for i in 0..40usize {
                huge_tex.push_str(&format!(
                    "Model_{i:02} & 0.{:03} & 8{}.5 & 1{}.2 \\\\\n",
                    100 + i,
                    i % 10,
                    i % 10
                ));
            }
            huge_tex.push_str("\\bottomrule\n\\end{tabular}\n\\end{table}\n\\end{document}\n");
            ws_dir.write_rel("huge.tex", huge_tex.as_bytes())?;

            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_huge_env", ws_dir.path())?;
            let clock = FakeClock::new(80_000);
            let fetcher = MockPaperFetcher::new(Vec::new());
            let config = PaperServiceConfig {
                tar_timeout: Duration::MAX,
                fetch_timeout: Duration::MAX,
                ..PaperServiceConfig::default()
            };
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            let exp_id = create_experiment_with_status(
                &store,
                &ws_id,
                "exp_huge",
                ExperimentStatus::Succeeded,
            )?;
            store.record_metrics(
                &exp_id,
                1,
                80_100,
                &[
                    ExtractedMetric::from_f64("loss", Some(1), None, 0.11, None, false),
                    ExtractedMetric::from_f64("acc", Some(1), None, 89.0, None, false),
                ],
            )?;

            let import_env = handle_paper_spec_envelope(
                &ctx,
                RequestId::new("req_huge_import")?,
                &PaperSpecInput {
                    mode: PaperSpecMode::Import,
                    doc_id: Some("huge_doc".to_owned()),
                    source_path: Some("huge.tex".to_owned()),
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await;
            assert!(import_env.len() <= MAX_ENVELOPE_BYTES);

            let sections_env = handle_paper_spec_envelope(
                &ctx,
                RequestId::new("req_huge_sections")?,
                &PaperSpecInput {
                    mode: PaperSpecMode::Sections,
                    doc_id: Some("huge_doc".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: Some(64),
                    exp_id: None,
                },
            )
            .await;
            assert!(sections_env.len() <= MAX_ENVELOPE_BYTES);
            let parsed_sections: ResponseEnvelope<PaperSpecData> =
                serde_json::from_str(sections_env.as_str())?;
            assert_eq!(parsed_sections.status, EnvelopeStatus::Ok);
            assert!(parsed_sections.truncated);

            let long_sec_env = handle_paper_spec_envelope(
                &ctx,
                RequestId::new("req_huge_sec")?,
                &PaperSpecInput {
                    mode: PaperSpecMode::Section,
                    doc_id: Some("huge_doc".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: Some("sec:long".to_owned()),
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await;
            assert!(long_sec_env.len() <= MAX_ENVELOPE_BYTES);
            let parsed_long_sec: ResponseEnvelope<PaperSpecData> =
                serde_json::from_str(long_sec_env.as_str())?;
            assert_eq!(parsed_long_sec.status, EnvelopeStatus::Ok);
            let sec_content = parsed_long_sec
                .data
                .and_then(|d| d.section)
                .and_then(|s| s.content)
                .ok_or("expected section content")?;
            assert!(sec_content.len() <= MAX_PAPER_SECTION_BYTES);

            let claims_env = handle_paper_spec_envelope(
                &ctx,
                RequestId::new("req_huge_claims")?,
                &PaperSpecInput {
                    mode: PaperSpecMode::Claims,
                    doc_id: Some("huge_doc".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: Some(120),
                    exp_id: Some(exp_id),
                },
            )
            .await;
            assert!(claims_env.len() <= MAX_ENVELOPE_BYTES);
            let parsed_claims: ResponseEnvelope<PaperSpecData> =
                serde_json::from_str(claims_env.as_str())?;
            assert_eq!(parsed_claims.status, EnvelopeStatus::Ok);
            assert!(parsed_claims.truncated);

            let search_env = handle_paper_spec_envelope(
                &ctx,
                RequestId::new("req_huge_search")?,
                &PaperSpecInput {
                    mode: PaperSpecMode::Search,
                    doc_id: Some("huge_doc".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: Some("Gradient checkpointing".to_owned()),
                    limit: Some(40),
                    exp_id: None,
                },
            )
            .await;
            assert!(search_env.len() <= MAX_ENVELOPE_BYTES);
            let parsed_search: ResponseEnvelope<PaperSpecData> =
                serde_json::from_str(search_env.as_str())?;
            assert_eq!(parsed_search.status, EnvelopeStatus::Ok);
            assert!(parsed_search.truncated);
            Ok(())
        })
    }

    #[test]
    fn local_source_path_validation_rejects_traversal_backslashes_and_control_chars()
    -> Result<(), Box<dyn Error>> {
        run_async(async {
            let ws_dir = TempDirGuard::new("path_validation")?;
            ws_dir.write_rel("papers/ok.tex", b"\\section{Ok}\nBody\n")?;
            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_path_val", ws_dir.path())?;
            let clock = FakeClock::new(90_000);
            let fetcher = MockPaperFetcher::new(Vec::new());
            let config = PaperServiceConfig::default();
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            let traversal_paths = [
                "/etc/passwd",
                "../escape.tex",
                "papers/../../escape.tex",
                r"papers\ok.tex",
                "C:/secret.tex",
            ];
            for bad in traversal_paths {
                let err = import_paper(
                    &ctx,
                    &PaperImportRequest {
                        doc_id: Some("bad_path_doc".to_owned()),
                        source: PaperImportSource::LocalTex(bad.to_owned()),
                        preferred_method: None,
                    },
                )
                .await
                .err()
                .ok_or("expected traversal path rejection")?;
                assert_eq!(
                    err.code(),
                    ErrorCode::PathTraversalDenied,
                    "expected PathTraversalDenied for {bad:?}"
                );
            }

            for bad_ctrl in ["papers/ok\0.tex", "papers/ok\n.tex", "   ", "."] {
                let err = import_paper(
                    &ctx,
                    &PaperImportRequest {
                        doc_id: Some("bad_ctrl_doc".to_owned()),
                        source: PaperImportSource::LocalTex(bad_ctrl.to_owned()),
                        preferred_method: None,
                    },
                )
                .await
                .err()
                .ok_or("expected control/invalid path rejection")?;
                assert_eq!(
                    err.code(),
                    ErrorCode::InvalidInput,
                    "expected InvalidInput for {bad_ctrl:?}"
                );
            }
            Ok(())
        })
    }

    #[test]
    fn tar_gz_reimport_wipes_stale_files_and_multi_doc_resolution_works()
    -> Result<(), Box<dyn Error>> {
        run_async(async {
            let ws_dir = TempDirGuard::new("tar_reimport_multidoc")?;
            let first_archive = build_tar_gz(&[
                TarEntrySpec {
                    name: "stale.tex",
                    typeflag: b'0',
                    linkname: "",
                    data: b"\\section{Stale}\nOld content.\n",
                },
                TarEntrySpec {
                    name: "main.tex",
                    typeflag: b'0',
                    linkname: "",
                    data: b"\\documentclass{article}\n\\title{First Archive}\n\\begin{document}\n\\section{First}\nAlpha\n\\end{document}\n",
                },
            ]);
            ws_dir.write_rel("archives/a.tar.gz", &first_archive)?;

            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_reimport_md", ws_dir.path())?;
            let clock = FakeClock::new(95_000);
            let fetcher = MockPaperFetcher::new(Vec::new());
            let config = PaperServiceConfig::default();
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            let doc1 = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Import,
                    doc_id: Some("doc_reimport".to_owned()),
                    source_path: Some("archives/a.tar.gz".to_owned()),
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            assert_eq!(
                doc1.doc.as_ref().and_then(|d| d.title.as_deref()),
                Some("First Archive")
            );
            let stale_path = ws_dir
                .path()
                .join(".siftrun")
                .join("papers")
                .join("doc_reimport")
                .join("src")
                .join("stale.tex");
            assert!(stale_path.exists());

            let single_doc_sections = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Sections,
                    doc_id: None,
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            assert_eq!(single_doc_sections.sections.len(), 1);
            assert_eq!(single_doc_sections.sections[0].title, "First");

            let second_archive = build_tar_gz(&[TarEntrySpec {
                name: "fresh.tex",
                typeflag: b'0',
                linkname: "",
                data: b"\\documentclass{article}\n\\title{Second Archive}\n\\begin{document}\n\\section{Fresh}\n\xE6\xB5\x8B\xE8\xAF\x95 keyword \xE5\x86\x85\xE5\xAE\xB9\n\\end{document}\n",
            }]);
            ws_dir.write_rel("archives/a.tar.gz", &second_archive)?;
            clock.advance(1_000);
            let doc1_v2 = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Import,
                    doc_id: Some("doc_reimport".to_owned()),
                    source_path: Some("archives/a.tar.gz".to_owned()),
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            assert_eq!(
                doc1_v2.doc.as_ref().and_then(|d| d.title.as_deref()),
                Some("Second Archive")
            );
            assert!(!stale_path.exists());

            ws_dir.write_rel(
                "second.tex",
                b"\\documentclass{article}\n\\title{Extra Doc}\n\\begin{document}\n\\section{Intro}\nBody\n\\end{document}\n",
            )?;
            let _ = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Import,
                    doc_id: None,
                    source_path: Some("second.tex".to_owned()),
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;

            let multi_sections = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Sections,
                    doc_id: None,
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            assert_eq!(multi_sections.docs.len(), 2);
            assert!(multi_sections.sections.is_empty());

            let multi_tables_err = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Tables,
                    doc_id: None,
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await
            .err()
            .ok_or("expected InvalidInput when multiple docs exist and doc_id is None")?;
            assert_eq!(multi_tables_err.code(), ErrorCode::InvalidInput);
            Ok(())
        })
    }

    #[test]
    fn arxiv_curl_args_enforce_https_only_globoff_and_option_terminator()
    -> Result<(), Box<dyn Error>> {
        let dest = PathBuf::from("source.tar.gz.part");
        let args = build_arxiv_curl_args(
            "2401.12345v2",
            &dest,
            Duration::from_secs(120),
            MAX_PAPER_ARCHIVE_BYTES,
        )?;
        assert_eq!(
            args,
            vec![
                "--fail",
                "--location",
                "--globoff",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--silent",
                "--show-error",
                "--max-time",
                "120",
                "--max-filesize",
                &MAX_PAPER_ARCHIVE_BYTES.to_string(),
                "-o",
                "source.tar.gz.part",
                "--",
                "https://arxiv.org/e-print/2401.12345v2",
            ]
        );

        let clamped_args = build_arxiv_curl_args(
            "2401.12345",
            &dest,
            Duration::MAX,
            MAX_PAPER_ARCHIVE_BYTES.saturating_mul(4),
        )?;
        let max_time_idx = clamped_args
            .iter()
            .position(|a| a == "--max-time")
            .ok_or("missing --max-time")?;
        assert_eq!(
            clamped_args.get(max_time_idx + 1).map(String::as_str),
            Some("86400")
        );
        let max_size_idx = clamped_args
            .iter()
            .position(|a| a == "--max-filesize")
            .ok_or("missing --max-filesize")?;
        assert_eq!(
            clamped_args.get(max_size_idx + 1).map(String::as_str),
            Some(MAX_PAPER_ARCHIVE_BYTES.to_string().as_str())
        );
        Ok(())
    }

    #[test]
    fn tar_relative_posix_paths_avoid_drive_colons_and_work_with_gnu_tar()
    -> Result<(), Box<dyn Error>> {
        run_async(async {
            let ws_dir = TempDirGuard::new("tar_rel_posix")?;
            let archive_abs = ws_dir.write_rel("archives/sub/paper.tar", b"placeholder")?;
            let canon_ws = ws_dir.path().canonicalize()?;
            let canon_archive = archive_abs.canonicalize()?;
            let rel_archive = workspace_relative_tar_path(&canon_ws, &canon_archive)?;
            assert_eq!(rel_archive, "archives/sub/paper.tar");
            assert!(!rel_archive.contains(':'));
            assert!(!rel_archive.contains('\\'));

            let dash_abs = ws_dir.write_rel("-dash.tar", b"placeholder")?;
            let rel_dash = workspace_relative_tar_path(&canon_ws, &dash_abs.canonicalize()?)?;
            assert_eq!(rel_dash, "./-dash.tar");
            assert!(!rel_dash.contains(':'));

            let plain_tar = build_raw_tar(&[TarEntrySpec {
                name: "main.tex",
                typeflag: b'0',
                linkname: "",
                data: b"\\documentclass{article}\n\\title{Relative Tar Ok}\n\\begin{document}\n\\section{Intro}\nHello tar.\n\\end{document}\n",
            }]);
            ws_dir.write_rel("archives/sub/paper.tar", &plain_tar)?;

            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_rel_tar", ws_dir.path())?;
            let clock = FakeClock::new(100_000);
            let fetcher = MockPaperFetcher::new(Vec::new());

            let default_cfg = PaperServiceConfig::default();
            let default_ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &default_cfg,
            };
            let doc = import_paper(
                &default_ctx,
                &PaperImportRequest {
                    doc_id: Some("rel_tar_default".to_owned()),
                    source: PaperImportSource::LocalTarGz("archives/sub/paper.tar".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;
            assert_eq!(doc.title.as_deref(), Some("Relative Tar Ok"));

            #[cfg(windows)]
            {
                let git_gnu_tar = Path::new(r"C:\Program Files\Git\usr\bin\tar.exe");
                if git_gnu_tar.is_file() {
                    let gnu_cfg = PaperServiceConfig {
                        tar_bin: git_gnu_tar.to_string_lossy().into_owned(),
                        ..PaperServiceConfig::default()
                    };
                    let gnu_ctx = PaperServiceContext {
                        config: &gnu_cfg,
                        ..default_ctx
                    };
                    let gnu_doc = import_paper(
                        &gnu_ctx,
                        &PaperImportRequest {
                            doc_id: Some("rel_tar_gnu_win".to_owned()),
                            source: PaperImportSource::LocalTarGz(
                                "archives/sub/paper.tar".to_owned(),
                            ),
                            preferred_method: None,
                        },
                    )
                    .await?;
                    assert_eq!(gnu_doc.title.as_deref(), Some("Relative Tar Ok"));
                }
            }
            Ok(())
        })
    }

    #[test]
    fn utf8_section_label_survives_mid_codepoint_512_byte_boundary() -> Result<(), Box<dyn Error>> {
        run_async(async {
            let ws_dir = TempDirGuard::new("utf8_label_boundary")?;
            let cjk_body = "\u{6c49}".repeat(200);
            let tex = format!(
                "\\documentclass{{article}}\n\\title{{UTF-8 Test}}\n\\begin{{document}}\n\\section{{CJK}}\\label{{sec:utf8}}\n{cjk_body}\n\\end{{document}}\n"
            );
            ws_dir.write_rel("utf8.tex", tex.as_bytes())?;

            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_utf8_label", ws_dir.path())?;
            let clock = FakeClock::new(110_000);
            let fetcher = MockPaperFetcher::new(Vec::new());
            let config = PaperServiceConfig::default();
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: Some("doc_utf8".to_owned()),
                    source: PaperImportSource::LocalTex("utf8.tex".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;

            let sections = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Sections,
                    doc_id: Some("doc_utf8".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: None,
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            assert_eq!(sections.sections.len(), 1);
            assert_eq!(sections.sections[0].label.as_deref(), Some("sec:utf8"));

            let by_label = handle_paper_spec(
                &ctx,
                &PaperSpecInput {
                    mode: PaperSpecMode::Section,
                    doc_id: Some("doc_utf8".to_owned()),
                    source_path: None,
                    arxiv_id: None,
                    section_id: Some("sec:utf8".to_owned()),
                    query: None,
                    limit: None,
                    exp_id: None,
                },
            )
            .await?;
            let section = by_label
                .section
                .ok_or("expected section lookup by sec:utf8")?;
            assert_eq!(section.label.as_deref(), Some("sec:utf8"));
            assert_eq!(section.title, "CJK");
            assert!(
                section
                    .content
                    .as_deref()
                    .is_some_and(|c| c.contains('\u{6c49}'))
            );
            Ok(())
        })
    }

    #[test]
    fn claim_verdict_ieee754_boundaries_and_formatted_latex_tolerances()
    -> Result<(), Box<dyn Error>> {
        assert_eq!(
            extract_tolerance_from_raw_cell(r"\textbf{82.5} $\pm$ \textbf{0.3}"),
            Some(0.3)
        );
        assert_eq!(
            extract_tolerance_from_raw_cell(r"0.250 $\pm$ \emph{0.010}"),
            Some(0.010)
        );
        assert_eq!(
            extract_tolerance_from_raw_cell(r"91.2 $\pm$ {\footnotesize 0.4}"),
            Some(0.4)
        );
        assert_eq!(
            extract_tolerance_from_raw_cell(r"1.2e-2 $\pm$ 1.0e-3"),
            Some(1.0e-3)
        );
        assert_eq!(
            extract_tolerance_from_raw_cell(r"82.5 $\pm$ \scriptsize{0.25}\%"),
            Some(0.25)
        );
        assert_eq!(
            extract_tolerance_from_raw_cell(r"82.5 $\pm$ \textcolor{red}{0.15}"),
            Some(0.15)
        );
        assert_eq!(extract_tolerance_from_raw_cell(r"82.5 $\pm$ -0.1"), None);
        assert_eq!(extract_tolerance_from_raw_cell(r"82.5"), None);

        let exp_id = ExperimentId::new("exp_ieee754")?;
        let make_metric = |name: &str, value: f64| -> Vec<MetricRecord> {
            vec![MetricRecord {
                metric_id: 1,
                exp_id: exp_id.clone(),
                name: name.to_owned(),
                step: Some(1),
                epoch: None,
                value_f64: Some(value),
                special_value: None,
                unit: None,
                is_anomaly: false,
                source_seq: 1,
                recorded_at_ms: 1,
            }]
        };

        let max_claim = PaperClaimRecord {
            claim_id: "c_max_ieee".to_owned(),
            doc_id: "d".to_owned(),
            table_id: "t".to_owned(),
            method_label: "M".to_owned(),
            metric_name: "acc".to_owned(),
            goal: GuardGoal::Max,
            expected_value: 0.8,
            tolerance: Some(0.1),
            unit: None,
            dataset: None,
            status: PaperClaimStatus::Unverified,
        };
        let max_exact = evaluate_claim_verdict(&max_claim, &make_metric("acc", 0.7));
        assert!(max_exact.passed);
        assert_eq!(max_exact.status, PaperClaimStatus::Verified);

        let max_outside = evaluate_claim_verdict(&max_claim, &make_metric("acc", 0.699));
        assert!(!max_outside.passed);
        assert_eq!(max_outside.status, PaperClaimStatus::Failed);

        let min_claim = PaperClaimRecord {
            claim_id: "c_min_ieee".to_owned(),
            doc_id: "d".to_owned(),
            table_id: "t".to_owned(),
            method_label: "M".to_owned(),
            metric_name: "loss".to_owned(),
            goal: GuardGoal::Min,
            expected_value: 0.7,
            tolerance: Some(0.2),
            unit: None,
            dataset: None,
            status: PaperClaimStatus::Unverified,
        };
        let min_exact = evaluate_claim_verdict(&min_claim, &make_metric("loss", 0.9));
        assert!(min_exact.passed);
        assert_eq!(min_exact.status, PaperClaimStatus::Verified);

        let min_outside = evaluate_claim_verdict(&min_claim, &make_metric("loss", 0.901));
        assert!(!min_outside.passed);
        assert_eq!(min_outside.status, PaperClaimStatus::Failed);

        run_async(async {
            let ws_dir = TempDirGuard::new("formatted_tol_e2e")?;
            ws_dir.write_rel(
                "paper.tex",
                r#"\documentclass{article}
\begin{document}
\section{Results}
\begin{table}[t]
\caption{Formatted Cells}
\begin{tabular}{lccc}
\toprule
Method & Acc $\uparrow$ & Loss $\downarrow$ & F1 $\uparrow$ \\
\midrule
Ours & \textbf{82.5} $\pm$ \textbf{0.3} & 0.250 $\pm$ \emph{0.010} & 91.2 $\pm$ {\footnotesize 0.4} \\
\bottomrule
\end{tabular}
\end{table}
\end{document}
"#
                .as_bytes(),
            )?;
            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_fmt_tol", ws_dir.path())?;
            let clock = FakeClock::new(120_000);
            let fetcher = MockPaperFetcher::new(Vec::new());
            let config = PaperServiceConfig::default();
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };
            import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: Some("doc_fmt_tol".to_owned()),
                    source: PaperImportSource::LocalTex("paper.tex".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;
            let claims = store.list_paper_claims("doc_fmt_tol", 10)?;
            assert_eq!(claims.len(), 3);
            let acc = claims
                .iter()
                .find(|c| c.metric_name.contains("Acc"))
                .ok_or("missing Acc claim")?;
            assert_eq!(acc.tolerance, Some(0.3));
            let loss = claims
                .iter()
                .find(|c| c.metric_name.contains("Loss"))
                .ok_or("missing Loss claim")?;
            assert_eq!(loss.tolerance, Some(0.010));
            let f1 = claims
                .iter()
                .find(|c| c.metric_name.contains("F1"))
                .ok_or("missing F1 claim")?;
            assert_eq!(f1.tolerance, Some(0.4));
            Ok(())
        })
    }

    #[test]
    fn reimport_cleans_up_readonly_extracted_files_and_dirs() -> Result<(), Box<dyn Error>> {
        run_async(async {
            let ws_dir = TempDirGuard::new("readonly_cleanup")?;
            let first = build_tar_gz(&[
                TarEntrySpec {
                    name: "sub/",
                    typeflag: b'5',
                    linkname: "",
                    data: b"",
                },
                TarEntrySpec {
                    name: "sub/ro.tex",
                    typeflag: b'0',
                    linkname: "",
                    data: b"\\section{RO}\nLocked.\n",
                },
                TarEntrySpec {
                    name: "main.tex",
                    typeflag: b'0',
                    linkname: "",
                    data: b"\\documentclass{article}\n\\title{RO First}\n\\begin{document}\n\\section{First}\nBody\n\\end{document}\n",
                },
            ]);
            ws_dir.write_rel("archives/ro.tar.gz", &first)?;

            let store = InMemoryStore::new();
            let ws_id = setup_workspace(&store, "ws_ro_cleanup", ws_dir.path())?;
            let clock = FakeClock::new(130_000);
            let fetcher = MockPaperFetcher::new(Vec::new());
            let config = PaperServiceConfig::default();
            let ctx = PaperServiceContext {
                store: &store,
                clock: &clock,
                workspace_id: &ws_id,
                workspace_root: ws_dir.path(),
                fetcher: &fetcher,
                config: &config,
            };

            import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: Some("doc_ro".to_owned()),
                    source: PaperImportSource::LocalTarGz("archives/ro.tar.gz".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;

            let sub_dir = ws_dir
                .path()
                .join(".siftrun")
                .join("papers")
                .join("doc_ro")
                .join("src")
                .join("sub");
            let ro_file = sub_dir.join("ro.tex");
            assert!(ro_file.exists());

            let mut file_perms = std::fs::metadata(&ro_file)?.permissions();
            file_perms.set_readonly(true);
            std::fs::set_permissions(&ro_file, file_perms)?;

            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;

                let mut dir_perms = std::fs::metadata(&sub_dir)?.permissions();
                dir_perms.set_mode(0o555);
                std::fs::set_permissions(&sub_dir, dir_perms)?;
            }

            let second = build_tar_gz(&[TarEntrySpec {
                name: "main.tex",
                typeflag: b'0',
                linkname: "",
                data: b"\\documentclass{article}\n\\title{RO Second}\n\\begin{document}\n\\section{Second}\nFresh.\n\\end{document}\n",
            }]);
            ws_dir.write_rel("archives/ro.tar.gz", &second)?;
            clock.advance(1_000);

            let reimported = import_paper(
                &ctx,
                &PaperImportRequest {
                    doc_id: Some("doc_ro".to_owned()),
                    source: PaperImportSource::LocalTarGz("archives/ro.tar.gz".to_owned()),
                    preferred_method: None,
                },
            )
            .await?;
            assert_eq!(reimported.title.as_deref(), Some("RO Second"));
            assert!(!ro_file.exists());
            Ok(())
        })
    }
}
