use std::path::{Component, Path, PathBuf};

use siftrun_core::{CoreError, validate_relative_path};

const WINDOWS_MAX_PATH_UTF16: usize = 260;

fn canonicalize_workspace_root(workspace_root: &Path) -> Result<PathBuf, CoreError> {
    let canonical_root = std::fs::canonicalize(workspace_root).map_err(|err| {
        CoreError::ExecutionFailure(format!(
            "failed to resolve workspace_root '{}': {err}",
            workspace_root.display()
        ))
    })?;
    if !canonical_root.is_dir() {
        return Err(CoreError::InvalidInput(format!(
            "workspace_root is not a directory: {}",
            workspace_root.display()
        )));
    }
    Ok(canonical_root)
}

fn is_windows_drive_relative(program: &str) -> bool {
    let bytes = program.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return bytes.len() == 2 || (bytes[2] != b'\\' && bytes[2] != b'/');
    }
    let path = Path::new(program);
    matches!(path.components().next(), Some(Component::Prefix(_))) && !path.is_absolute()
}

pub fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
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

pub fn resolve_workspace_cwd(workspace_root: &Path, cwd_rel: &str) -> Result<PathBuf, CoreError> {
    let normalized = validate_relative_path(cwd_rel)?;
    let canonical_root = canonicalize_workspace_root(workspace_root)?;

    let mut candidate = canonical_root.clone();
    if normalized != "." {
        for segment in normalized.split('/') {
            candidate.push(segment);
        }
    }

    let canonical_cwd = std::fs::canonicalize(&candidate).map_err(|err| {
        CoreError::ExecutionFailure(format!(
            "failed to resolve working directory '{cwd_rel}': {err}"
        ))
    })?;

    if !canonical_cwd.starts_with(&canonical_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "cwd_rel '{cwd_rel}' resolves outside workspace_root"
        )));
    }

    if !canonical_cwd.is_dir() {
        return Err(CoreError::InvalidInput(format!(
            "cwd_rel '{cwd_rel}' is not a directory"
        )));
    }

    Ok(canonical_cwd)
}

pub fn resolve_local_program(
    workspace_root: &Path,
    canonical_cwd: &Path,
    program: &str,
) -> Result<PathBuf, CoreError> {
    if program.contains('\0') {
        return Err(CoreError::InvalidInput(
            "command executable must not contain NUL byte".to_owned(),
        ));
    }
    if program.trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "command must contain a non-empty executable".to_owned(),
        ));
    }

    let program_path = Path::new(program);
    if !program.contains('/') && !program.contains('\\') {
        if is_windows_drive_relative(program) {
            return Err(CoreError::InvalidInput(format!(
                "drive-relative executable path is not allowed: '{program}'"
            )));
        }
        if program == "." || program == ".." {
            return Err(CoreError::InvalidInput(format!(
                "relative executable '{program}' must specify a file name"
            )));
        }
        return Ok(PathBuf::from(program));
    }

    if program_path.is_absolute() {
        return Ok(PathBuf::from(program));
    }

    if is_windows_drive_relative(program) || program_path.has_root() {
        return Err(CoreError::InvalidInput(format!(
            "non-absolute rooted or drive-relative executable path is not allowed: '{program}'"
        )));
    }

    let canonical_root = canonicalize_workspace_root(workspace_root)?;
    let canonical_cwd = std::fs::canonicalize(canonical_cwd).map_err(|err| {
        CoreError::ExecutionFailure(format!(
            "failed to resolve working directory '{}': {err}",
            canonical_cwd.display()
        ))
    })?;
    if !canonical_cwd.starts_with(&canonical_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "working directory '{}' resolves outside workspace_root",
            canonical_cwd.display()
        )));
    }

    let mut normalized = canonical_cwd.clone();
    let mut last_non_empty: Option<&str> = None;
    for segment in program.split(['/', '\\']) {
        if segment.is_empty() {
            continue;
        }
        last_non_empty = Some(segment);
        if segment == "." {
            continue;
        }
        if segment == ".." {
            if !normalized.pop() || !normalized.starts_with(&canonical_root) {
                return Err(CoreError::PathTraversalDenied(format!(
                    "relative executable '{program}' resolves outside workspace_root"
                )));
            }
            continue;
        }
        let mut seg_components = Path::new(segment).components();
        if !matches!(
            (seg_components.next(), seg_components.next()),
            (Some(Component::Normal(_)), None)
        ) {
            return Err(CoreError::InvalidInput(format!(
                "relative executable '{program}' contains invalid path segment '{segment}'"
            )));
        }
        normalized.push(segment);
    }

    if !normalized.starts_with(&canonical_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "relative executable '{program}' resolves outside workspace_root"
        )));
    }

    if program.ends_with('/')
        || program.ends_with('\\')
        || matches!(last_non_empty, None | Some(".") | Some(".."))
        || normalized == canonical_root
        || normalized == canonical_cwd
    {
        return Err(CoreError::InvalidInput(format!(
            "relative executable '{program}' must specify a file name"
        )));
    }

    let Some(parent) = normalized.parent() else {
        return Err(CoreError::InvalidInput(format!(
            "relative executable '{program}' must have a parent directory"
        )));
    };
    let Some(file_name) = normalized.file_name() else {
        return Err(CoreError::InvalidInput(format!(
            "relative executable '{program}' must specify a file name"
        )));
    };

    let resolved = if parent.exists() {
        let canonical_parent = std::fs::canonicalize(parent).map_err(|err| {
            CoreError::ExecutionFailure(format!(
                "failed to resolve parent directory for executable '{program}': {err}"
            ))
        })?;
        if !canonical_parent.starts_with(&canonical_root) {
            return Err(CoreError::PathTraversalDenied(format!(
                "relative executable '{program}' parent resolves outside workspace_root"
            )));
        }
        canonical_parent.join(file_name)
    } else {
        normalized
    };

    Ok(strip_windows_verbatim_prefix(&resolved))
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use siftrun_core::ErrorCode;

    use super::{resolve_local_program, resolve_workspace_cwd, strip_windows_verbatim_prefix};

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(prefix: &str) -> Result<Self, Box<dyn Error>> {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = std::env::temp_dir().join(format!(
                "siftrun_path_guard_{prefix}_{}_{}_{}",
                std::process::id(),
                nanos,
                seq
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

    #[test]
    fn strip_windows_verbatim_prefix_handles_drive_unc_and_long_paths() {
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new(r"\\?\C:\Users\dev\exp_sub\run_local.cmd")),
            PathBuf::from(r"C:\Users\dev\exp_sub\run_local.cmd")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new(r"\\?\d:\repo\.venv\Scripts\python.exe")),
            PathBuf::from(r"d:\repo\.venv\Scripts\python.exe")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new(r"\\?\UNC\server\share\repo\run.cmd")),
            PathBuf::from(r"\\server\share\repo\run.cmd")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new(r"\\?\unc\server\share\run.cmd")),
            PathBuf::from(r"\\server\share\run.cmd")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new("/home/user/repo/run.sh")),
            PathBuf::from("/home/user/repo/run.sh")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new(r"C:\already\normal.cmd")),
            PathBuf::from(r"C:\already\normal.cmd")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new(
                r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\run.cmd"
            )),
            PathBuf::from(r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\run.cmd")
        );

        let long_path = format!(r"\\?\C:\{}\run.cmd", "a".repeat(260));
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new(&long_path)),
            PathBuf::from(&long_path)
        );
    }

    #[test]
    fn resolve_local_program_handles_bare_absolute_relative_and_rejections()
    -> Result<(), Box<dyn Error>> {
        let root = TempDirGuard::new("resolve_cases")?;
        let workspace = root.path().join("workspace");
        let exp_sub = workspace.join("exp_sub");
        let shared_bin = workspace.join("shared").join("bin");
        std::fs::create_dir_all(&exp_sub)?;
        std::fs::create_dir_all(&shared_bin)?;

        let cwd = resolve_workspace_cwd(&workspace, "exp_sub")?;
        let expected_workspace = strip_windows_verbatim_prefix(&std::fs::canonicalize(&workspace)?);

        for bare in ["python", "git", "pytest", "cargo"] {
            assert_eq!(
                resolve_local_program(&workspace, &cwd, bare)?,
                PathBuf::from(bare)
            );
        }

        let current_exe = std::env::current_exe()?;
        let current_exe_str = current_exe.to_string_lossy().into_owned();
        assert_eq!(
            resolve_local_program(&workspace, &cwd, &current_exe_str)?,
            PathBuf::from(&current_exe_str)
        );

        for invalid in [
            "",
            "   ",
            "python\0bad",
            "./run\0.sh",
            "C:foo.exe",
            "C:sub/foo.exe",
            "C:",
            ".",
            "..",
            "./",
            "sub/",
            "sub\\",
            "sub/.",
            "sub/sub2/..",
            "./..",
        ] {
            let err = resolve_local_program(&workspace, &cwd, invalid)
                .err()
                .ok_or_else(|| format!("expected invalid input for '{invalid}'"))?;
            assert_eq!(err.code(), ErrorCode::InvalidInput, "program='{invalid}'");
        }

        for traversal in [
            "../../outside_escape.cmd",
            "../../outside_escape.sh",
            "../../",
            "../../workspace/exp_sub/run.sh",
        ] {
            let err = resolve_local_program(&workspace, &cwd, traversal)
                .err()
                .ok_or_else(|| format!("expected traversal error for '{traversal}'"))?;
            assert_eq!(
                err.code(),
                ErrorCode::PathTraversalDenied,
                "program='{traversal}'"
            );
        }

        let sibling = resolve_local_program(&workspace, &cwd, "../shared/bin/tool")?;
        assert_eq!(
            sibling,
            expected_workspace.join("shared").join("bin").join("tool")
        );

        let missing_parent = resolve_local_program(&workspace, &cwd, "./missing_dir/tool")?;
        assert_eq!(
            missing_parent,
            expected_workspace
                .join("exp_sub")
                .join("missing_dir")
                .join("tool")
        );

        Ok(())
    }

    #[test]
    fn resolve_local_program_canonicalizes_parent_only_and_guards_symlink_parents()
    -> Result<(), Box<dyn Error>> {
        let root = TempDirGuard::new("symlink_guard")?;
        let workspace = root.path().join("workspace");
        let venv_bin = workspace.join("exp_sub").join(".venv").join("bin");
        let outside_dir = root.path().join("outside");
        std::fs::create_dir_all(&venv_bin)?;
        std::fs::create_dir_all(&outside_dir)?;
        let outside_python = outside_dir.join("real_python");
        std::fs::write(&outside_python, b"stub")?;

        let cwd = resolve_workspace_cwd(&workspace, "exp_sub")?;
        let expected_workspace = strip_windows_verbatim_prefix(&std::fs::canonicalize(&workspace)?);

        let venv_python_link = venv_bin.join("python");
        #[cfg(unix)]
        let file_link_created =
            std::os::unix::fs::symlink(&outside_python, &venv_python_link).is_ok();
        #[cfg(windows)]
        let file_link_created =
            std::os::windows::fs::symlink_file(&outside_python, &venv_python_link).is_ok();

        if file_link_created {
            let resolved = resolve_local_program(&workspace, &cwd, ".venv/bin/python")?;
            assert_eq!(
                resolved,
                expected_workspace
                    .join("exp_sub")
                    .join(".venv")
                    .join("bin")
                    .join("python")
            );
            assert!(resolved.starts_with(&expected_workspace));
        }

        let escape_parent = workspace.join("exp_sub").join("escape_bin");
        #[cfg(unix)]
        let dir_link_created = std::os::unix::fs::symlink(&outside_dir, &escape_parent).is_ok();
        #[cfg(windows)]
        let dir_link_created =
            std::os::windows::fs::symlink_dir(&outside_dir, &escape_parent).is_ok();

        if dir_link_created {
            let err = resolve_local_program(&workspace, &cwd, "escape_bin/real_python")
                .err()
                .ok_or("expected symlinked parent traversal denial")?;
            assert_eq!(err.code(), ErrorCode::PathTraversalDenied);
        }

        Ok(())
    }
}
