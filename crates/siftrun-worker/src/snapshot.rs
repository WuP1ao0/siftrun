use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use siftrun_core::{
    ArtifactChangeKind, ArtifactDelta, ArtifactEntry, ArtifactRef, CaptureArtifactsSpec, CoreError,
    ExperimentId, MAX_ARTIFACT_DELTA_ENTRIES, MAX_ARTIFACT_EXCERPT_BYTES, MAX_SNAPSHOT_FILE_BYTES,
    MAX_WORKSPACE_WALK_DEPTH, MAX_WORKSPACE_WALK_ENTRIES, Sha256, truncate_utf8_bytes,
    validate_relative_path,
};

pub const MAX_ARTIFACT_HASH_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_PERSISTED_ARTIFACTS: usize = 512;
pub const MAX_INLINE_DELTA_ENTRIES: usize = 24;
pub const MAX_WORKSPACE_TREE_ENTRIES: usize = 16;
pub const MAX_WORKSPACE_TREE_WALK_ENTRIES: usize = 512;
pub const ARTIFACT_ROLLUP_MIN_GROUP_SIZE: usize = 4;

const CHECKPOINT_SUFFIXES: &[&str] = &[
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".bin",
    ".h5",
    ".weights",
    ".model",
];

const SUMMARY_METRIC_BASENAMES: &[&str] = &[
    "metrics.json",
    "eval.json",
    "results.json",
    "summary.json",
    "report.json",
];

pub const EXCLUDED_WORKSPACE_DIRS: &[&str] = &[
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".siftrun",
    "node_modules",
    "target",
    ".idea",
    ".vscode",
    "wandb",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotEntry {
    pub path_rel: String,
    pub size_bytes: u64,
    pub mtime_ms: Option<i64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkspaceSnapshot {
    pub entries: Vec<SnapshotEntry>,
    pub walk_truncated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotPhase {
    Pre,
    Post,
}

impl SnapshotPhase {
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Pre => "pre",
            Self::Post => "post",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputedArtifactDelta {
    pub delta: ArtifactDelta,
    pub persisted_entries: Vec<ArtifactEntry>,
}

pub fn is_excluded_directory(name: &str) -> bool {
    EXCLUDED_WORKSPACE_DIRS
        .iter()
        .any(|excluded| excluded.eq_ignore_ascii_case(name))
}

pub fn normalize_walk_path(raw: &str) -> Option<String> {
    if raw.is_empty() || raw.chars().any(char::is_control) || raw.contains('\0') {
        return None;
    }
    let normalized = raw.replace('\\', "/");
    if normalized.starts_with('/') {
        return None;
    }
    let mut segments = Vec::new();
    for segment in normalized.split('/') {
        if segment.is_empty() || segment == "." {
            return None;
        }
        if segment == ".." {
            return None;
        }
        segments.push(segment);
    }
    if segments.is_empty() {
        return None;
    }
    let candidate = segments.join("/");
    if !Path::new(&candidate)
        .components()
        .all(|component| matches!(component, Component::Normal(_)))
    {
        return None;
    }
    let validated = validate_relative_path(&candidate).ok()?;
    if validated == "." || validated != candidate {
        return None;
    }
    Some(validated)
}

pub fn inline_delta_limit(spec: &CaptureArtifactsSpec) -> usize {
    match spec.max_entries {
        Some(max_entries) => usize::try_from(max_entries)
            .unwrap_or(MAX_INLINE_DELTA_ENTRIES)
            .min(MAX_INLINE_DELTA_ENTRIES),
        None => MAX_INLINE_DELTA_ENTRIES,
    }
}

type RollupGroupKey = (Option<String>, Option<String>, u8);

struct CompactedCandidate {
    entry: ArtifactEntry,
    is_key: bool,
    is_rollup: bool,
}

const fn change_kind_rank(kind: ArtifactChangeKind) -> u8 {
    match kind {
        ArtifactChangeKind::Created => 0,
        ArtifactChangeKind::Deleted => 1,
        ArtifactChangeKind::Modified => 2,
        ArtifactChangeKind::Present => 3,
    }
}

fn path_parent_and_basename(path_rel: &str) -> (Option<&str>, &str) {
    match path_rel.rsplit_once('/') {
        Some((parent, basename)) if !parent.is_empty() => (Some(parent), basename),
        Some((_, basename)) => (None, basename),
        None => (None, path_rel),
    }
}

fn extract_lowercase_extension(basename: &str) -> Option<String> {
    let (stem, ext) = basename.rsplit_once('.')?;
    if stem.is_empty()
        || ext.is_empty()
        || ext.contains(':')
        || ext.contains('/')
        || ext.contains('\\')
        || ext.chars().any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return None;
    }
    Some(ext.to_ascii_lowercase())
}

fn is_key_artifact_path(path_rel: &str) -> bool {
    let lower_path = path_rel.to_ascii_lowercase();
    if CHECKPOINT_SUFFIXES
        .iter()
        .any(|suffix| lower_path.ends_with(suffix))
    {
        return true;
    }
    let (_, basename) = path_parent_and_basename(&lower_path);
    if basename.contains("checkpoint") || basename.contains("ckpt") {
        return true;
    }
    SUMMARY_METRIC_BASENAMES.contains(&basename)
}

fn format_rollup_path(parent_dir: Option<&str>, ext: Option<&str>, count: usize) -> String {
    match (parent_dir, ext) {
        (Some(parent), Some(ext)) => format!("{parent}/*.{ext} [{count} files]"),
        (None, Some(ext)) => format!("*.{ext} [{count} files]"),
        (Some(parent), None) => format!("{parent}/* [{count} files]"),
        (None, None) => format!("* [{count} files]"),
    }
}

fn compact_artifact_entries_internal(
    entries: Vec<ArtifactEntry>,
    max_entries: usize,
) -> (Vec<CompactedCandidate>, u32) {
    let mut candidates: Vec<CompactedCandidate> = Vec::new();
    let mut groups: BTreeMap<RollupGroupKey, Vec<ArtifactEntry>> = BTreeMap::new();
    for entry in entries {
        if is_key_artifact_path(&entry.path_rel) {
            candidates.push(CompactedCandidate {
                entry,
                is_key: true,
                is_rollup: false,
            });
            continue;
        }
        let (parent_dir, basename) = path_parent_and_basename(&entry.path_rel);
        let ext = extract_lowercase_extension(basename);
        let key = (
            parent_dir.map(str::to_owned),
            ext,
            change_kind_rank(entry.change_kind),
        );
        groups.entry(key).or_default().push(entry);
    }
    for ((parent_dir, ext, _kind_rank), group) in groups {
        if group.len() >= ARTIFACT_ROLLUP_MIN_GROUP_SIZE {
            if let Some(first) = group.first() {
                let count = group.len();
                let total_size = group
                    .iter()
                    .fold(0u64, |acc, item| acc.saturating_add(item.size_bytes));
                let rolled_up = ArtifactEntry {
                    path_rel: format_rollup_path(parent_dir.as_deref(), ext.as_deref(), count),
                    change_kind: first.change_kind,
                    size_bytes: total_size,
                    sha256: None,
                    mtime_ms: None,
                    is_text: false,
                    text_excerpt: None,
                };
                candidates.push(CompactedCandidate {
                    entry: rolled_up,
                    is_key: false,
                    is_rollup: true,
                });
            }
        } else {
            for entry in group {
                candidates.push(CompactedCandidate {
                    entry,
                    is_key: false,
                    is_rollup: false,
                });
            }
        }
    }
    let extra_omitted = if candidates.len() > max_entries {
        candidates.sort_by(|left, right| {
            right
                .is_key
                .cmp(&left.is_key)
                .then_with(|| left.entry.path_rel.cmp(&right.entry.path_rel))
                .then_with(|| {
                    change_kind_rank(left.entry.change_kind)
                        .cmp(&change_kind_rank(right.entry.change_kind))
                })
        });
        let overflow = candidates.len().saturating_sub(max_entries);
        candidates.truncate(max_entries);
        u32::try_from(overflow).unwrap_or(u32::MAX)
    } else {
        0
    };
    candidates.sort_by(|left, right| {
        left.entry
            .path_rel
            .cmp(&right.entry.path_rel)
            .then_with(|| {
                change_kind_rank(left.entry.change_kind)
                    .cmp(&change_kind_rank(right.entry.change_kind))
            })
    });
    (candidates, extra_omitted)
}

pub fn compact_artifact_entries_for_envelope(
    entries: Vec<ArtifactEntry>,
    max_entries: usize,
) -> (Vec<ArtifactEntry>, u32) {
    let (candidates, extra_omitted) = compact_artifact_entries_internal(entries, max_entries);
    let compacted = candidates
        .into_iter()
        .map(|candidate| candidate.entry)
        .collect();
    (compacted, extra_omitted)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GlobToken {
    StarStarSlash,
    StarStar,
    Star,
    Any,
    Literal(char),
}

fn tokenize_glob(pattern: &str) -> Vec<GlobToken> {
    let normalized = pattern.replace('\\', "/");
    let chars: Vec<char> = normalized.chars().collect();
    let mut tokens = Vec::new();
    let mut idx = 0usize;
    while idx < chars.len() {
        match chars[idx] {
            '*' => {
                if chars.get(idx + 1) == Some(&'*') {
                    if chars.get(idx + 2) == Some(&'/') {
                        tokens.push(GlobToken::StarStarSlash);
                        idx += 3;
                    } else {
                        tokens.push(GlobToken::StarStar);
                        idx += 2;
                    }
                } else {
                    tokens.push(GlobToken::Star);
                    idx += 1;
                }
            }
            '?' => {
                tokens.push(GlobToken::Any);
                idx += 1;
            }
            ch => {
                tokens.push(GlobToken::Literal(ch));
                idx += 1;
            }
        }
    }
    tokens
}

pub fn glob_matches(pattern: &str, path_rel: &str) -> bool {
    if pattern.chars().any(char::is_control) {
        return false;
    }
    let tokens = tokenize_glob(pattern);
    let chars: Vec<char> = path_rel.chars().collect();
    let cols = chars.len() + 1;
    let mut current = vec![false; cols];
    current[0] = true;
    for token in tokens {
        let mut next = vec![false; cols];
        match token {
            GlobToken::StarStarSlash => {
                let mut any_prior = false;
                for col in 0..cols {
                    let consumed = col > 0 && chars[col - 1] == '/' && any_prior;
                    next[col] = current[col] || consumed;
                    any_prior = any_prior || current[col];
                }
            }
            GlobToken::StarStar => {
                next[0] = current[0];
                for col in 1..cols {
                    next[col] = current[col] || next[col - 1];
                }
            }
            GlobToken::Star => {
                next[0] = current[0];
                for col in 1..cols {
                    next[col] = current[col] || (next[col - 1] && chars[col - 1] != '/');
                }
            }
            GlobToken::Any => {
                for col in 1..cols {
                    next[col] = current[col - 1] && chars[col - 1] != '/';
                }
            }
            GlobToken::Literal(literal) => {
                for col in 1..cols {
                    next[col] = current[col - 1] && chars[col - 1] == literal;
                }
            }
        }
        current = next;
    }
    current[chars.len()]
}

pub fn walk_workspace(root: &Path, spec: &CaptureArtifactsSpec) -> WorkspaceSnapshot {
    walk_workspace_with_limit(root, spec, MAX_WORKSPACE_WALK_ENTRIES)
}

pub(crate) fn walk_workspace_with_limit(
    root: &Path,
    spec: &CaptureArtifactsSpec,
    entry_limit: usize,
) -> WorkspaceSnapshot {
    let mut snapshot = WorkspaceSnapshot::default();
    let limit = entry_limit.min(MAX_WORKSPACE_WALK_ENTRIES);
    if limit == 0 {
        return snapshot;
    }
    let mut stack: Vec<(PathBuf, String, usize)> = vec![(root.to_path_buf(), String::new(), 0)];
    while let Some((dir_path, rel_prefix, dir_depth)) = stack.pop() {
        let read_dir = match std::fs::read_dir(&dir_path) {
            Ok(read_dir) => read_dir,
            Err(_) => continue,
        };
        let mut children: Vec<(String, PathBuf)> = Vec::new();
        for entry_result in read_dir {
            let entry = match entry_result {
                Ok(entry) => entry,
                Err(_) => continue,
            };
            let name = match entry.file_name().into_string() {
                Ok(name) => name,
                Err(_) => continue,
            };
            if name.chars().any(char::is_control) || name.contains('/') || name.contains('\\') {
                continue;
            }
            children.push((name, entry.path()));
        }
        children.sort_by(|left, right| left.0.cmp(&right.0));
        let mut child_dirs: Vec<(PathBuf, String, usize)> = Vec::new();
        for (name, path) in children {
            let metadata = match std::fs::symlink_metadata(&path) {
                Ok(metadata) => metadata,
                Err(_) => continue,
            };
            let file_type = metadata.file_type();
            if file_type.is_symlink() {
                continue;
            }
            let dir_excluded = is_excluded_directory(&name);
            let rel = if rel_prefix.is_empty() {
                name
            } else {
                format!("{rel_prefix}/{name}")
            };
            let Some(normalized) = normalize_walk_path(&rel) else {
                continue;
            };
            if normalized != rel {
                continue;
            }
            if file_type.is_dir() {
                if dir_excluded {
                    continue;
                }
                let depth = dir_depth.saturating_add(1);
                if depth > MAX_WORKSPACE_WALK_DEPTH {
                    snapshot.walk_truncated = true;
                    continue;
                }
                child_dirs.push((path, rel, depth));
            } else if file_type.is_file() {
                if !spec.globs.is_empty() && !spec.globs.iter().any(|glob| glob_matches(glob, &rel))
                {
                    continue;
                }
                let mtime_ms = metadata.modified().ok().and_then(|modified| {
                    modified
                        .duration_since(UNIX_EPOCH)
                        .ok()
                        .and_then(|duration| i64::try_from(duration.as_millis()).ok())
                });
                if snapshot.entries.len() >= limit {
                    snapshot.walk_truncated = true;
                    snapshot
                        .entries
                        .sort_by(|left, right| left.path_rel.cmp(&right.path_rel));
                    return snapshot;
                }
                snapshot.entries.push(SnapshotEntry {
                    path_rel: rel,
                    size_bytes: metadata.len(),
                    mtime_ms,
                });
            }
        }
        for child in child_dirs.into_iter().rev() {
            stack.push(child);
        }
    }
    snapshot
        .entries
        .sort_by(|left, right| left.path_rel.cmp(&right.path_rel));
    snapshot
}

pub fn snapshot_rel_path(exp_id: &ExperimentId, phase: SnapshotPhase) -> String {
    format!(
        ".siftrun/snapshots/{}.{}.tsv",
        exp_id.as_str(),
        phase.suffix()
    )
}

fn encode_snapshot_tsv(snapshot: &WorkspaceSnapshot) -> String {
    let mut output = String::new();
    for entry in &snapshot.entries {
        let line = format!(
            "{}\t{}\t{}\n",
            entry.path_rel,
            entry.size_bytes,
            entry.mtime_ms.unwrap_or(0)
        );
        if output.len().saturating_add(line.len()) > MAX_SNAPSHOT_FILE_BYTES {
            break;
        }
        output.push_str(&line);
    }
    output
}

fn io_storage_error(context: &str, err: std::io::Error) -> CoreError {
    CoreError::StorageFailure(format!("{context}: {err}"))
}

pub fn persist_snapshot(
    root: &Path,
    exp_id: &ExperimentId,
    phase: SnapshotPhase,
    snapshot: &WorkspaceSnapshot,
) -> Result<ArtifactRef, CoreError> {
    let rel = snapshot_rel_path(exp_id, phase);
    let artifact_ref = ArtifactRef::new(&rel)?;
    let abs_path = root.join(artifact_ref.as_str());
    let Some(parent) = abs_path.parent() else {
        return Err(CoreError::StorageFailure(
            "snapshot target has no parent directory".to_owned(),
        ));
    };
    std::fs::create_dir_all(parent)
        .map_err(|err| io_storage_error("create snapshot directory", err))?;
    let bytes = encode_snapshot_tsv(snapshot);
    let pid = std::process::id();
    let base = format!("{}.{}", exp_id.as_str(), phase.suffix());
    let mut last_err: Option<std::io::Error> = None;
    for attempt in 0..32u64 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let tmp_path = parent.join(format!(".{base}.{pid}.{nanos}.{attempt}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(mut file) => {
                if let Err(err) = file.write_all(bytes.as_bytes()) {
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(io_storage_error("write snapshot temp file", err));
                }
                let _ = file.sync_all();
                drop(file);
                if let Err(err) = std::fs::rename(&tmp_path, &abs_path) {
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(io_storage_error("rename snapshot temp file", err));
                }
                return Ok(artifact_ref);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                last_err = Some(err);
                continue;
            }
            Err(err) => return Err(io_storage_error("create snapshot temp file", err)),
        }
    }
    let reason = last_err.map_or_else(|| "unknown".to_owned(), |err| err.to_string());
    Err(CoreError::StorageFailure(format!(
        "failed to allocate unique snapshot temp file: {reason}"
    )))
}

fn compute_file_sha256(path: &Path, size_bytes: u64) -> Option<String> {
    if size_bytes > MAX_ARTIFACT_HASH_BYTES {
        return None;
    }
    let file = File::open(path).ok()?;
    let read_limit = MAX_ARTIFACT_HASH_BYTES.saturating_add(1);
    let mut reader = file.take(read_limit);
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 8192];
    let mut total = 0u64;
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => read,
            Err(_) => return None,
        };
        total = total.saturating_add(u64::try_from(read).unwrap_or(0));
        if total > MAX_ARTIFACT_HASH_BYTES {
            return None;
        }
        hasher.update(&buffer[..read]);
    }
    Some(hasher.finalize_hex())
}

fn classify_text_prefix(bytes: &[u8], file_truncated: bool) -> Option<String> {
    if bytes.is_empty() {
        return Some(String::new());
    }
    if bytes.contains(&0) {
        return None;
    }
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(err) if err.error_len().is_none() && file_truncated => {
            match std::str::from_utf8(&bytes[..err.valid_up_to()]) {
                Ok(text) => text,
                Err(_) => return None,
            }
        }
        Err(_) => return None,
    };
    let mut total_chars = 0usize;
    let mut control_chars = 0usize;
    for ch in text.chars() {
        total_chars = total_chars.saturating_add(1);
        if ch != '\t' && ch != '\n' && ch != '\r' && ch.is_control() {
            control_chars = control_chars.saturating_add(1);
        }
    }
    if total_chars > 0 && control_chars.saturating_mul(20) > total_chars {
        return None;
    }
    Some(truncate_utf8_bytes(text, MAX_ARTIFACT_EXCERPT_BYTES))
}

fn read_text_excerpt(path: &Path, size_bytes: u64) -> (bool, Option<String>) {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(_) => return (false, None),
    };
    let limit = u64::try_from(MAX_ARTIFACT_EXCERPT_BYTES).unwrap_or(u64::MAX);
    let mut reader = file.take(limit);
    let mut bytes = Vec::new();
    if reader.read_to_end(&mut bytes).is_err() {
        return (false, None);
    }
    let file_truncated = size_bytes > u64::try_from(bytes.len()).unwrap_or(0);
    match classify_text_prefix(&bytes, file_truncated) {
        Some(excerpt) => (true, Some(excerpt)),
        None => (false, None),
    }
}

fn apply_read_snapshot_entry(
    workspace_root: &Path,
    post_entry: &SnapshotEntry,
    change_kind: ArtifactChangeKind,
) -> ArtifactEntry {
    let abs_path = workspace_root.join(&post_entry.path_rel);
    let sha256 = compute_file_sha256(&abs_path, post_entry.size_bytes);
    let (is_text, text_excerpt) = read_text_excerpt(&abs_path, post_entry.size_bytes);
    ArtifactEntry {
        path_rel: post_entry.path_rel.clone(),
        change_kind,
        size_bytes: post_entry.size_bytes,
        sha256,
        mtime_ms: post_entry.mtime_ms,
        is_text,
        text_excerpt,
    }
}

pub fn compute_artifact_delta(
    workspace_root: &Path,
    exp_id: &ExperimentId,
    pre: &WorkspaceSnapshot,
    post: &WorkspaceSnapshot,
    inline_limit: usize,
) -> ComputedArtifactDelta {
    let pre_map: BTreeMap<&str, &SnapshotEntry> = pre
        .entries
        .iter()
        .map(|entry| (entry.path_rel.as_str(), entry))
        .collect();
    let post_map: BTreeMap<&str, &SnapshotEntry> = post
        .entries
        .iter()
        .map(|entry| (entry.path_rel.as_str(), entry))
        .collect();
    let mut paths: Vec<&str> = pre_map.keys().chain(post_map.keys()).copied().collect();
    paths.sort_unstable();
    paths.dedup();
    let mut entries: Vec<ArtifactEntry> = Vec::new();
    let mut total_bytes_delta: i128 = 0;
    for path_rel in paths {
        let before = pre_map.get(path_rel).copied();
        let after = post_map.get(path_rel).copied();
        match (before, after) {
            (None, Some(post_entry)) => {
                let size = i128::from(post_entry.size_bytes);
                total_bytes_delta = total_bytes_delta.saturating_add(size);
                entries.push(apply_read_snapshot_entry(
                    workspace_root,
                    post_entry,
                    ArtifactChangeKind::Created,
                ));
            }
            (Some(pre_entry), None) => {
                let size = i128::from(pre_entry.size_bytes);
                total_bytes_delta = total_bytes_delta.saturating_sub(size);
                entries.push(ArtifactEntry {
                    path_rel: pre_entry.path_rel.clone(),
                    change_kind: ArtifactChangeKind::Deleted,
                    size_bytes: pre_entry.size_bytes,
                    sha256: None,
                    mtime_ms: pre_entry.mtime_ms,
                    is_text: false,
                    text_excerpt: None,
                });
            }
            (Some(pre_entry), Some(post_entry)) => {
                let changed = pre_entry.size_bytes != post_entry.size_bytes
                    || pre_entry.mtime_ms != post_entry.mtime_ms;
                if !changed {
                    continue;
                }
                let delta = i128::from(post_entry.size_bytes)
                    .saturating_sub(i128::from(pre_entry.size_bytes));
                total_bytes_delta = total_bytes_delta.saturating_add(delta);
                entries.push(apply_read_snapshot_entry(
                    workspace_root,
                    post_entry,
                    ArtifactChangeKind::Modified,
                ));
            }
            (None, None) => {}
        }
    }
    entries.sort_by(|left, right| {
        left.path_rel
            .cmp(&right.path_rel)
            .then_with(|| left.change_kind.as_str().cmp(right.change_kind.as_str()))
    });
    let total_entries_len = entries.len();
    let persisted_entries: Vec<ArtifactEntry> = entries
        .iter()
        .take(MAX_PERSISTED_ARTIFACTS)
        .cloned()
        .collect();
    let capped_limit = inline_limit
        .min(MAX_INLINE_DELTA_ENTRIES)
        .min(MAX_ARTIFACT_DELTA_ENTRIES);
    let inline_candidates: Vec<ArtifactEntry> = entries
        .into_iter()
        .map(|mut entry| {
            entry.text_excerpt = None;
            entry
        })
        .collect();
    let (inline_entries, extra_omitted) =
        compact_artifact_entries_for_envelope(inline_candidates, capped_limit);
    let mut delta = ArtifactDelta {
        exp_id: exp_id.clone(),
        entries: inline_entries,
        total_bytes_delta: i64::try_from(total_bytes_delta).unwrap_or(if total_bytes_delta < 0 {
            i64::MIN
        } else {
            i64::MAX
        }),
        walk_truncated: pre.walk_truncated
            || post.walk_truncated
            || total_entries_len > MAX_PERSISTED_ARTIFACTS,
        omitted_entries: 0u32.saturating_add(extra_omitted),
    };
    let _ = delta.normalize_and_cap();
    ComputedArtifactDelta {
        delta,
        persisted_entries,
    }
}

fn strip_tree_overview_metadata(entry: &mut ArtifactEntry) {
    entry.sha256 = None;
    entry.mtime_ms = None;
    entry.text_excerpt = None;
}

pub fn workspace_tree_from_persisted(entries: Vec<ArtifactEntry>) -> Vec<ArtifactEntry> {
    let (mut compacted, _) =
        compact_artifact_entries_for_envelope(entries, MAX_WORKSPACE_TREE_ENTRIES);
    for entry in &mut compacted {
        strip_tree_overview_metadata(entry);
    }
    compacted
}

pub fn walk_workspace_tree(root: &Path) -> Vec<ArtifactEntry> {
    let spec = CaptureArtifactsSpec::default();
    let snapshot = walk_workspace_with_limit(root, &spec, MAX_WORKSPACE_TREE_WALK_ENTRIES);
    let raw_entries: Vec<ArtifactEntry> = snapshot
        .entries
        .into_iter()
        .map(|entry| ArtifactEntry {
            path_rel: entry.path_rel,
            change_kind: ArtifactChangeKind::Present,
            size_bytes: entry.size_bytes,
            sha256: None,
            mtime_ms: None,
            is_text: false,
            text_excerpt: None,
        })
        .collect();
    let (compacted, _) = compact_artifact_entries_internal(raw_entries, MAX_WORKSPACE_TREE_ENTRIES);
    compacted
        .into_iter()
        .map(|mut candidate| {
            if !candidate.is_rollup {
                let abs_path = root.join(&candidate.entry.path_rel);
                let (is_text, _) = read_text_excerpt(&abs_path, candidate.entry.size_bytes);
                candidate.entry.is_text = is_text;
            }
            strip_tree_overview_metadata(&mut candidate.entry);
            candidate.entry
        })
        .collect()
}
