use std::path::{Path, PathBuf};

use siftrun_core::{CoreError, validate_relative_path};

pub fn resolve_workspace_cwd(workspace_root: &Path, cwd_rel: &str) -> Result<PathBuf, CoreError> {
    let normalized = validate_relative_path(cwd_rel)?;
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
