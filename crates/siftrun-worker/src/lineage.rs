use std::collections::BTreeMap;
use std::io::{self, ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use siftrun_core::{
    ExperimentId, MAX_GIT_OUTPUT_BYTES, RunLineage, Sha256, canonical_command_fingerprint,
    canonical_env_fingerprint, extract_hyperparams, validate_relative_path,
};

const GIT_SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(2);
const REV_PARSE_STDOUT_LIMIT: u64 = 256;
const DIFF_STREAM_CHUNK_BYTES: usize = 8 * 1024;
const CHILD_EXIT_POLL_INTERVAL: Duration = Duration::from_millis(5);

#[cfg(windows)]
const WINDOWS_CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct GitStreamResult<T> {
    value: T,
    truncated: bool,
    exited_ok: bool,
}

fn terminate_and_reap(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn wait_child_until_deadline(child: &mut Child, deadline: Instant) -> Option<ExitStatus> {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status),
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    terminate_and_reap(child);
                    return None;
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(remaining.min(CHILD_EXIT_POLL_INTERVAL));
            }
            Err(_) => {
                terminate_and_reap(child);
                return None;
            }
        }
    }
}

fn run_git_with_reader<T, F>(
    dir: &Path,
    args: &[&str],
    timeout: Duration,
    reader_fn: F,
) -> Option<GitStreamResult<T>>
where
    T: Send + 'static,
    F: FnOnce(ChildStdout) -> io::Result<(T, bool)> + Send + 'static,
{
    #[cfg(windows)]
    use std::os::windows::process::CommandExt as _;

    let mut cmd = Command::new("git");
    cmd.args(args)
        .current_dir(dir)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(WINDOWS_CREATE_NO_WINDOW);

    let mut child = cmd.spawn().ok()?;
    let Some(stdout) = child.stdout.take() else {
        terminate_and_reap(&mut child);
        return None;
    };

    let deadline = Instant::now() + timeout;
    let (tx, rx) = mpsc::channel();
    if std::thread::Builder::new()
        .name("siftrun-git-read".to_owned())
        .spawn(move || {
            let outcome = reader_fn(stdout);
            let _ = tx.send(outcome);
        })
        .is_err()
    {
        terminate_and_reap(&mut child);
        return None;
    }

    let remaining = deadline.saturating_duration_since(Instant::now());
    let (value, truncated) = match rx.recv_timeout(remaining) {
        Ok(Ok(pair)) => pair,
        Ok(Err(_)) | Err(_) => {
            terminate_and_reap(&mut child);
            return None;
        }
    };

    if truncated {
        terminate_and_reap(&mut child);
        return Some(GitStreamResult {
            value,
            truncated: true,
            exited_ok: false,
        });
    }

    let status = wait_child_until_deadline(&mut child, deadline)?;
    Some(GitStreamResult {
        value,
        truncated: false,
        exited_ok: status.success(),
    })
}

pub(crate) fn resolve_git_dir(workspace_root: &Path, cwd_rel: &str) -> PathBuf {
    let Ok(normalized) = validate_relative_path(cwd_rel) else {
        return workspace_root.to_path_buf();
    };
    if normalized == "." {
        return workspace_root.to_path_buf();
    }
    let candidate = workspace_root.join(&normalized);
    if !candidate.is_dir() {
        return workspace_root.to_path_buf();
    }
    if let (Ok(canon_root), Ok(canon_candidate)) =
        (workspace_root.canonicalize(), candidate.canonicalize())
        && !canon_candidate.starts_with(&canon_root)
    {
        return workspace_root.to_path_buf();
    }
    candidate
}

pub(crate) fn parse_git_head_stdout(bytes: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(bytes).ok()?;
    let trimmed = text.trim();
    if trimmed.len() == 40 && trimmed.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        Some(trimmed.to_ascii_lowercase())
    } else {
        None
    }
}

fn unquote_git_path(raw: &str) -> String {
    let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return raw.to_owned();
    };
    let bytes = inner.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' && idx + 1 < bytes.len() {
            let next = bytes[idx + 1];
            match next {
                b'\\' => {
                    out.push(b'\\');
                    idx += 2;
                }
                b'"' => {
                    out.push(b'"');
                    idx += 2;
                }
                b't' => {
                    out.push(b'\t');
                    idx += 2;
                }
                b'n' => {
                    out.push(b'\n');
                    idx += 2;
                }
                b'r' => {
                    out.push(b'\r');
                    idx += 2;
                }
                b'0'..=b'3'
                    if idx + 3 < bytes.len()
                        && (b'0'..=b'7').contains(&bytes[idx + 2])
                        && (b'0'..=b'7').contains(&bytes[idx + 3]) =>
                {
                    let val = ((next - b'0') << 6)
                        | ((bytes[idx + 2] - b'0') << 3)
                        | (bytes[idx + 3] - b'0');
                    out.push(val);
                    idx += 4;
                }
                other => {
                    out.push(other);
                    idx += 2;
                }
            }
        } else {
            out.push(bytes[idx]);
            idx += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn split_rename_paths(rest: &str) -> Option<(&str, &str)> {
    let bytes = rest.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut idx = 0usize;
    while idx < bytes.len() {
        let byte = bytes[idx];
        if escaped {
            escaped = false;
            idx += 1;
            continue;
        }
        if in_quotes && byte == b'\\' {
            escaped = true;
            idx += 1;
            continue;
        }
        if byte == b'"' {
            in_quotes = !in_quotes;
            idx += 1;
            continue;
        }
        if !in_quotes && bytes[idx..].starts_with(b" -> ") {
            return Some((&rest[..idx], &rest[idx + 4..]));
        }
        idx += 1;
    }
    None
}

fn is_ignored_status_path(raw: &str) -> bool {
    let unquoted = unquote_git_path(raw);
    let normalized = unquoted.replace('\\', "/");
    normalized
        .split('/')
        .any(|segment| segment == ".venv" || segment == ".siftrun")
}

fn is_ignored_porcelain_line(line: &str) -> bool {
    let bytes = line.as_bytes();
    if bytes.len() < 4 || !bytes[0].is_ascii() || !bytes[1].is_ascii() || bytes[2] != b' ' {
        return false;
    }
    let x = bytes[0];
    let y = bytes[1];
    let path_part = &line[3..];
    if path_part.is_empty() {
        return false;
    }
    if matches!(x, b'R' | b'C') || matches!(y, b'R' | b'C') {
        if let Some((orig_path, new_path)) = split_rename_paths(path_part) {
            return is_ignored_status_path(orig_path) && is_ignored_status_path(new_path);
        }
        return false;
    }
    is_ignored_status_path(path_part)
}

pub(crate) fn porcelain_status_is_dirty(bytes: &[u8]) -> bool {
    let text = String::from_utf8_lossy(bytes);
    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        if !is_ignored_porcelain_line(line) {
            return true;
        }
    }
    false
}

pub(crate) fn hash_bounded_stream<R: Read>(
    mut reader: R,
    max_bytes: usize,
) -> io::Result<(String, bool)> {
    let mut hasher = Sha256::new();
    let mut total_read = 0usize;
    let mut truncated = false;
    let mut buf = [0u8; DIFF_STREAM_CHUNK_BYTES];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(count) => {
                let remaining = max_bytes.saturating_sub(total_read);
                let to_hash = count.min(remaining);
                if to_hash > 0 {
                    hasher.update(&buf[..to_hash]);
                }
                total_read = total_read.saturating_add(count);
                if total_read > max_bytes {
                    truncated = true;
                    break;
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok((hasher.finalize_hex(), truncated))
}

fn capture_git_head(git_dir: &Path) -> Option<String> {
    let result = run_git_with_reader(
        git_dir,
        &["rev-parse", "--verify", "HEAD"],
        GIT_SUBPROCESS_TIMEOUT,
        |stdout| {
            let mut out = Vec::new();
            stdout.take(REV_PARSE_STDOUT_LIMIT).read_to_end(&mut out)?;
            let truncated = u64::try_from(out.len()).unwrap_or(u64::MAX) >= REV_PARSE_STDOUT_LIMIT;
            Ok((out, truncated))
        },
    )?;
    if result.truncated || !result.exited_ok {
        return None;
    }
    parse_git_head_stdout(&result.value)
}

fn capture_git_dirty(git_dir: &Path) -> bool {
    let limit = u64::try_from(MAX_GIT_OUTPUT_BYTES)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let Some(result) = run_git_with_reader(
        git_dir,
        &["status", "--porcelain=v1", "--untracked-files=normal"],
        GIT_SUBPROCESS_TIMEOUT,
        move |stdout| {
            let mut out = Vec::new();
            stdout.take(limit).read_to_end(&mut out)?;
            let truncated = out.len() > MAX_GIT_OUTPUT_BYTES;
            Ok((out, truncated))
        },
    ) else {
        return false;
    };
    if result.truncated {
        return true;
    }
    if !result.exited_ok {
        return false;
    }
    porcelain_status_is_dirty(&result.value)
}

fn capture_dirty_diff_hash(git_dir: &Path) -> (Option<String>, bool) {
    let limit = u64::try_from(MAX_GIT_OUTPUT_BYTES)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let Some(result) = run_git_with_reader(
        git_dir,
        &["diff", "--no-color", "--no-ext-diff", "--binary", "HEAD"],
        GIT_SUBPROCESS_TIMEOUT,
        move |stdout| hash_bounded_stream(stdout.take(limit), MAX_GIT_OUTPUT_BYTES),
    ) else {
        return (None, false);
    };
    if result.truncated {
        return (Some(result.value), true);
    }
    if !result.exited_ok {
        return (None, false);
    }
    (Some(result.value), false)
}

pub fn capture_run_lineage(
    exp_id: &ExperimentId,
    workspace_root: &Path,
    cwd_rel: &str,
    command: &[String],
    env: &BTreeMap<String, String>,
    now_ms: i64,
) -> RunLineage {
    let command_fingerprint = canonical_command_fingerprint(command, cwd_rel, env);
    let env_fingerprint = canonical_env_fingerprint(env);
    let hyperparams = extract_hyperparams(command);

    let git_dir = resolve_git_dir(workspace_root, cwd_rel);
    let git_head = capture_git_head(&git_dir);
    let (git_dirty, dirty_diff_sha256, diff_truncated) = if git_head.is_some() {
        let dirty = capture_git_dirty(&git_dir);
        if dirty {
            let (diff_sha, truncated) = capture_dirty_diff_hash(&git_dir);
            (true, diff_sha, truncated)
        } else {
            (false, None, false)
        }
    } else {
        (false, None, false)
    };

    RunLineage {
        exp_id: exp_id.clone(),
        git_head,
        git_dirty,
        dirty_diff_sha256,
        diff_truncated,
        command_fingerprint,
        env_fingerprint,
        hyperparams,
        created_at_ms: now_ms,
    }
}
