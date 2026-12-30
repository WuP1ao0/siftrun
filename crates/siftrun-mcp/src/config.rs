use std::path::{Path, PathBuf};

use siftrun_core::{CoreError, WorkspaceConfig, WorkspaceId, validate_relative_path};

use crate::McpAppError;

pub const DEFAULT_CONFIG_FILENAME: &str = "siftrun.toml";
pub const DEFAULT_WORKSPACE_ID: &str = "default";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedWorkspace {
    pub workspace_root: PathBuf,
    pub config: WorkspaceConfig,
    pub config_source: Option<PathBuf>,
    pub db_path: PathBuf,
    pub artifacts_dir: PathBuf,
}

pub fn load_workspace(
    workspace_root_input: &Path,
    explicit_config_path: Option<&Path>,
) -> Result<LoadedWorkspace, McpAppError> {
    if workspace_root_input.exists() && !workspace_root_input.is_dir() {
        return Err(McpAppError::Config(format!(
            "workspace path is not a directory: {}",
            workspace_root_input.display()
        )));
    }
    if !workspace_root_input.exists() {
        std::fs::create_dir_all(workspace_root_input)?;
    }
    let workspace_root = std::fs::canonicalize(workspace_root_input)?;

    let (config, config_source) = match explicit_config_path {
        Some(path) => {
            let resolved = if path.is_absolute() {
                path.to_path_buf()
            } else {
                workspace_root.join(path)
            };
            if !resolved.is_file() {
                return Err(McpAppError::Config(format!(
                    "explicit config file does not exist: {}",
                    resolved.display()
                )));
            }
            let parsed = read_and_validate_toml(&resolved)?;
            (parsed, Some(resolved))
        }
        None => {
            let default_path = workspace_root.join(DEFAULT_CONFIG_FILENAME);
            if default_path.exists() {
                if !default_path.is_file() {
                    return Err(McpAppError::Config(format!(
                        "default config path is not a file: {}",
                        default_path.display()
                    )));
                }
                let parsed = read_and_validate_toml(&default_path)?;
                (parsed, Some(default_path))
            } else {
                let default_id = WorkspaceId::new(DEFAULT_WORKSPACE_ID)?;
                let default_cfg = WorkspaceConfig::default_for_workspace(default_id);
                default_cfg.validate()?;
                (default_cfg, None)
            }
        }
    };

    let db_rel = validate_relative_path(&config.db_rel_path)?;
    if db_rel == "." {
        return Err(McpAppError::Core(CoreError::InvalidInput(
            "db_rel_path must refer to a file path inside the workspace".to_owned(),
        )));
    }
    let artifacts_rel = validate_relative_path(&config.artifacts_rel_dir)?;

    let db_path = workspace_root.join(&db_rel);
    let artifacts_dir = if artifacts_rel == "." {
        workspace_root.clone()
    } else {
        workspace_root.join(&artifacts_rel)
    };

    if let Some(db_parent) = db_path.parent() {
        ensure_dir_within_workspace(&workspace_root, db_parent)?;
    }
    ensure_dir_within_workspace(&workspace_root, &artifacts_dir)?;

    Ok(LoadedWorkspace {
        workspace_root,
        config,
        config_source,
        db_path,
        artifacts_dir,
    })
}

fn read_and_validate_toml(path: &Path) -> Result<WorkspaceConfig, McpAppError> {
    let raw = std::fs::read_to_string(path).map_err(|err| {
        McpAppError::Config(format!("failed to read config '{}': {err}", path.display()))
    })?;
    let parsed: WorkspaceConfig = toml::from_str(&raw).map_err(|err| {
        McpAppError::Config(format!(
            "failed to parse config '{}': {err}",
            path.display()
        ))
    })?;
    parsed.validate()?;
    #[cfg(feature = "ssh")]
    {
        for (name, profile) in &parsed.ssh_profiles {
            siftrun_exec::validate_ssh_profile(name, profile)?;
        }
    }
    Ok(parsed)
}

fn ensure_dir_within_workspace(
    canonical_workspace_root: &Path,
    target_dir: &Path,
) -> Result<(), McpAppError> {
    std::fs::create_dir_all(target_dir)?;
    let canonical_target = std::fs::canonicalize(target_dir)?;
    if !canonical_target.starts_with(canonical_workspace_root) {
        return Err(McpAppError::Core(CoreError::PathTraversalDenied(format!(
            "directory '{}' escapes workspace root '{}'",
            target_dir.display(),
            canonical_workspace_root.display()
        ))));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::time::{SystemTime, UNIX_EPOCH};

    use siftrun_core::CONFIG_SCHEMA_VERSION;

    use super::*;

    struct TempWorkspace {
        path: PathBuf,
    }

    impl TempWorkspace {
        fn new(label: &str) -> Result<Self, Box<dyn Error>> {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "siftrun_mcp_cfg_{label}_{}_{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir)?;
            Ok(Self { path: dir })
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempWorkspace {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn loads_defaults_and_creates_siftrun_dirs_when_toml_absent() -> Result<(), Box<dyn Error>> {
        let ws = TempWorkspace::new("defaults")?;
        let loaded = load_workspace(ws.path(), None)?;
        assert_eq!(loaded.config.config_version, CONFIG_SCHEMA_VERSION);
        assert_eq!(loaded.config.workspace_id.as_str(), DEFAULT_WORKSPACE_ID);
        assert!(loaded.config_source.is_none());
        assert!(loaded.artifacts_dir.is_dir());
        assert!(
            loaded
                .db_path
                .parent()
                .is_some_and(|parent| parent.is_dir())
        );
        Ok(())
    }

    #[test]
    fn rejects_unsupported_config_version_and_path_traversal() -> Result<(), Box<dyn Error>> {
        let ws = TempWorkspace::new("bad_version")?;
        std::fs::write(
            ws.path().join("siftrun.toml"),
            "config_version = 2\nworkspace_id = \"lab\"\n",
        )?;
        assert!(load_workspace(ws.path(), None).is_err());

        let ws_missing_ver = TempWorkspace::new("missing_version")?;
        std::fs::write(
            ws_missing_ver.path().join("siftrun.toml"),
            "workspace_id = \"lab\"\n",
        )?;
        assert!(load_workspace(ws_missing_ver.path(), None).is_err());

        let ws_trav = TempWorkspace::new("traversal")?;
        std::fs::write(
            ws_trav.path().join("siftrun.toml"),
            "config_version = 1\nworkspace_id = \"lab\"\ndb_rel_path = \"../escape.sqlite3\"\n",
        )?;
        assert!(load_workspace(ws_trav.path(), None).is_err());

        let ws_explicit_missing = TempWorkspace::new("explicit_missing")?;
        assert!(
            load_workspace(
                ws_explicit_missing.path(),
                Some(Path::new("does_not_exist.toml"))
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn loads_valid_versioned_toml() -> Result<(), Box<dyn Error>> {
        let ws = TempWorkspace::new("valid_toml")?;
        std::fs::write(
            ws.path().join("siftrun.toml"),
            "config_version = 1\n\
             workspace_id = \"gpu_lab_01\"\n\
             db_rel_path = \".siftrun/custom.sqlite3\"\n\
             artifacts_rel_dir = \".siftrun/raw_logs\"\n\
             default_timeout_secs = 600\n\
             require_audit = false\n",
        )?;
        let loaded = load_workspace(ws.path(), None)?;
        assert_eq!(loaded.config.workspace_id.as_str(), "gpu_lab_01");
        assert_eq!(loaded.config.default_timeout_secs, 600);
        assert!(loaded.config_source.is_some());
        assert!(loaded.artifacts_dir.ends_with("raw_logs"));
        assert!(loaded.artifacts_dir.is_dir());
        Ok(())
    }
}
