use std::path::{Path, PathBuf};

use siftrun_core::{CoreError, WorkspaceConfig, WorkspaceId, validate_relative_path};
use siftrun_worker::{MANUSIFT_WORKER_ENTRY_MODULE, ManuSiftAdapterConfig};

use crate::McpAppError;
use crate::cli::{AuditorLayerOverrides, AuditorOverrides};

pub const DEFAULT_CONFIG_FILENAME: &str = "siftrun.toml";
pub const DEFAULT_WORKSPACE_ID: &str = "default";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExternalAuditorKind {
    #[default]
    Noop,
    ManuSift,
}

impl ExternalAuditorKind {
    pub fn parse(raw: &str) -> Result<Self, McpAppError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "noop" => Ok(Self::Noop),
            "manusift" => Ok(Self::ManuSift),
            _ => Err(McpAppError::Config(format!(
                "invalid auditor.kind '{raw}': expected 'noop' or 'manusift'"
            ))),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditorFileConfig {
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub executable: Option<PathBuf>,
    #[serde(default)]
    pub dir: Option<PathBuf>,
    #[serde(default)]
    pub prefix_args: Option<Vec<String>>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub struct McpFileConfig {
    #[serde(flatten)]
    pub workspace: WorkspaceConfig,
    #[serde(default)]
    pub auditor: Option<AuditorFileConfig>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExternalAuditorConfig {
    pub kind: ExternalAuditorKind,
    pub executable: Option<PathBuf>,
    pub prefix_args: Option<Vec<String>>,
    pub dir: Option<PathBuf>,
    pub timeout_ms: Option<u64>,
}

impl ExternalAuditorConfig {
    pub fn to_manusift_adapter_config(&self) -> Option<ManuSiftAdapterConfig> {
        if self.kind != ExternalAuditorKind::ManuSift {
            return None;
        }
        if let Some(ref executable) = self.executable {
            let mut cfg = ManuSiftAdapterConfig::for_python(executable);
            if let Some(ref prefix_args) = self.prefix_args {
                cfg = cfg.with_prefix_args(prefix_args.clone());
            }
            return Some(cfg);
        }
        if let Some(ref dir) = self.dir {
            let (executable, prefix_args) = resolve_auditor_dir_command(dir);
            return Some(ManuSiftAdapterConfig::new(executable, prefix_args));
        }
        let mut cfg = ManuSiftAdapterConfig::default();
        if let Some(ref prefix_args) = self.prefix_args {
            cfg = cfg.with_prefix_args(prefix_args.clone());
        }
        Some(cfg)
    }
}

pub fn resolve_auditor_dir_command(dir: &Path) -> (PathBuf, Vec<String>) {
    let venv_python = if cfg!(windows) {
        dir.join(".venv").join("Scripts").join("python.exe")
    } else {
        dir.join(".venv").join("bin").join("python")
    };
    if venv_python.is_file() {
        return (
            venv_python,
            vec!["-m".to_owned(), MANUSIFT_WORKER_ENTRY_MODULE.to_owned()],
        );
    }
    (
        PathBuf::from("uv"),
        vec![
            "run".to_owned(),
            "--directory".to_owned(),
            dir.to_string_lossy().into_owned(),
            "--no-sync".to_owned(),
            "python".to_owned(),
            "-m".to_owned(),
            MANUSIFT_WORKER_ENTRY_MODULE.to_owned(),
        ],
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedWorkspace {
    pub workspace_root: PathBuf,
    pub config: WorkspaceConfig,
    pub auditor: ExternalAuditorConfig,
    pub config_source: Option<PathBuf>,
    pub db_path: PathBuf,
    pub artifacts_dir: PathBuf,
}

pub fn load_workspace(
    workspace_root_input: &Path,
    explicit_config_path: Option<&Path>,
) -> Result<LoadedWorkspace, McpAppError> {
    load_workspace_with_overrides(
        workspace_root_input,
        explicit_config_path,
        &AuditorOverrides::default(),
    )
}

pub fn load_workspace_with_overrides(
    workspace_root_input: &Path,
    explicit_config_path: Option<&Path>,
    auditor_overrides: &AuditorOverrides,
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

    let (config, file_auditor, config_source) = match explicit_config_path {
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
            (parsed.workspace, parsed.auditor, Some(resolved))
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
                (parsed.workspace, parsed.auditor, Some(default_path))
            } else {
                let default_id = WorkspaceId::new(DEFAULT_WORKSPACE_ID)?;
                let default_cfg = WorkspaceConfig::default_for_workspace(default_id);
                default_cfg.validate()?;
                (default_cfg, None, None)
            }
        }
    };

    let auditor =
        resolve_external_auditor_config(&workspace_root, file_auditor.as_ref(), auditor_overrides)?;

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
        auditor,
        config_source,
        db_path,
        artifacts_dir,
    })
}

fn validate_non_empty_path(path: &Path, field: &str) -> Result<(), McpAppError> {
    if path.as_os_str().is_empty() || path.to_str().is_some_and(|text| text.trim().is_empty()) {
        return Err(McpAppError::Config(format!("{field} must not be empty")));
    }
    Ok(())
}

fn validate_layer(
    layer: &AuditorLayerOverrides,
    source_label: &str,
) -> Result<Option<ExternalAuditorKind>, McpAppError> {
    let kind = match layer.kind.as_deref() {
        Some(raw) => Some(ExternalAuditorKind::parse(raw)?),
        None => None,
    };
    if let Some(ref exe) = layer.executable {
        validate_non_empty_path(exe, &format!("{source_label}.executable"))?;
    }
    if let Some(ref dir) = layer.dir {
        validate_non_empty_path(dir, &format!("{source_label}.dir"))?;
    }
    Ok(kind)
}

fn resolve_dir_path(base_dir: Option<&Path>, dir: &Path) -> PathBuf {
    if dir.is_absolute() {
        return dir.to_path_buf();
    }
    match base_dir {
        Some(base) => base.join(dir),
        None => dir.to_path_buf(),
    }
}

pub fn resolve_external_auditor_config(
    workspace_root: &Path,
    file_auditor: Option<&AuditorFileConfig>,
    overrides: &AuditorOverrides,
) -> Result<ExternalAuditorConfig, McpAppError> {
    let file_kind = match file_auditor.and_then(|section| section.kind.as_deref()) {
        Some(raw) => Some(ExternalAuditorKind::parse(raw)?),
        None => None,
    };
    if let Some(section) = file_auditor {
        if let Some(ref exe) = section.executable {
            validate_non_empty_path(exe, "auditor.executable")?;
        }
        if let Some(ref dir) = section.dir {
            validate_non_empty_path(dir, "auditor.dir")?;
        }
        if let Some(timeout_ms) = section.timeout_ms
            && timeout_ms == 0
        {
            return Err(McpAppError::Config(
                "auditor.timeout_ms must be greater than zero".to_owned(),
            ));
        }
    }

    let env_kind = validate_layer(&overrides.env, "env.auditor")?;
    let cli_kind = validate_layer(&overrides.cli, "cli.auditor")?;

    let explicit_kind = cli_kind.or(env_kind).or(file_kind);
    let timeout_ms = file_auditor.and_then(|section| section.timeout_ms);
    let file_prefix_args = file_auditor.and_then(|section| section.prefix_args.clone());
    let file_executable = file_auditor.and_then(|section| section.executable.clone());
    let file_dir = file_auditor.and_then(|section| section.dir.clone());

    let cwd = std::env::current_dir().ok();
    let (executable, dir, prefix_args) = if let Some(ref cli_exe) = overrides.cli.executable {
        (Some(cli_exe.clone()), None, file_prefix_args)
    } else if let Some(ref cli_dir) = overrides.cli.dir {
        (None, Some(resolve_dir_path(cwd.as_deref(), cli_dir)), None)
    } else if let Some(ref env_exe) = overrides.env.executable {
        (Some(env_exe.clone()), None, file_prefix_args)
    } else if let Some(ref env_dir) = overrides.env.dir {
        (None, Some(resolve_dir_path(cwd.as_deref(), env_dir)), None)
    } else if let Some(exe) = file_executable {
        (Some(exe), None, file_prefix_args)
    } else if let Some(dir_path) = file_dir {
        (
            None,
            Some(resolve_dir_path(Some(workspace_root), &dir_path)),
            None,
        )
    } else {
        (None, None, file_prefix_args)
    };

    let has_auditor_target = executable.is_some() || dir.is_some();
    let inferred_kind = if has_auditor_target {
        ExternalAuditorKind::ManuSift
    } else {
        ExternalAuditorKind::Noop
    };
    let kind = explicit_kind.unwrap_or(inferred_kind);

    Ok(ExternalAuditorConfig {
        kind,
        executable,
        prefix_args,
        dir,
        timeout_ms,
    })
}

fn read_and_validate_toml(path: &Path) -> Result<McpFileConfig, McpAppError> {
    let raw = std::fs::read_to_string(path).map_err(|err| {
        McpAppError::Config(format!("failed to read config '{}': {err}", path.display()))
    })?;
    let parsed: McpFileConfig = toml::from_str(&raw).map_err(|err| {
        McpAppError::Config(format!(
            "failed to parse config '{}': {err}",
            path.display()
        ))
    })?;
    parsed.workspace.validate()?;
    #[cfg(feature = "ssh")]
    {
        for (name, profile) in &parsed.workspace.ssh_profiles {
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
        assert_eq!(loaded.auditor.kind, ExternalAuditorKind::Noop);
        assert!(loaded.auditor.to_manusift_adapter_config().is_none());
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
            "config_version = 99\nworkspace_id = \"lab\"\n",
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
        assert_eq!(loaded.auditor.kind, ExternalAuditorKind::Noop);
        assert!(loaded.config_source.is_some());
        assert!(loaded.artifacts_dir.ends_with("raw_logs"));
        assert!(loaded.artifacts_dir.is_dir());
        Ok(())
    }

    #[test]
    fn parses_optional_auditor_section_and_rejects_invalid_values() -> Result<(), Box<dyn Error>> {
        let ws = TempWorkspace::new("auditor_section")?;
        std::fs::write(
            ws.path().join("siftrun.toml"),
            "config_version = 1\n\
             workspace_id = \"audit_lab\"\n\
             require_audit = true\n\n\
             [auditor]\n\
             kind = \"manusift\"\n\
             executable = \"uv\"\n\
             prefix_args = [\"run\", \"--directory\", \"/opt/ManuSift\", \"--no-sync\", \"python\", \"-m\", \"manusift_runtime.worker_entry\"]\n\
             timeout_ms = 12000\n",
        )?;
        let loaded = load_workspace(ws.path(), None)?;
        assert_eq!(loaded.config.workspace_id.as_str(), "audit_lab");
        assert!(loaded.config.require_audit);
        assert_eq!(loaded.auditor.kind, ExternalAuditorKind::ManuSift);
        assert_eq!(loaded.auditor.timeout_ms, Some(12_000));
        let adapter_cfg = loaded
            .auditor
            .to_manusift_adapter_config()
            .ok_or("expected manusift adapter config")?;
        assert_eq!(adapter_cfg.executable, PathBuf::from("uv"));
        assert_eq!(
            adapter_cfg.prefix_args,
            vec![
                "run",
                "--directory",
                "/opt/ManuSift",
                "--no-sync",
                "python",
                "-m",
                MANUSIFT_WORKER_ENTRY_MODULE,
            ]
        );
        assert!(adapter_cfg.temp_dir.is_none());

        let ws_bad_kind = TempWorkspace::new("bad_auditor_kind")?;
        std::fs::write(
            ws_bad_kind.path().join("siftrun.toml"),
            "config_version = 1\nworkspace_id = \"lab\"\n\n[auditor]\nkind = \"invalid\"\n",
        )?;
        assert!(matches!(
            load_workspace(ws_bad_kind.path(), None),
            Err(McpAppError::Config(_))
        ));

        let ws_empty_exe = TempWorkspace::new("empty_auditor_exe")?;
        std::fs::write(
            ws_empty_exe.path().join("siftrun.toml"),
            "config_version = 1\nworkspace_id = \"lab\"\n\n[auditor]\nkind = \"manusift\"\nexecutable = \"   \"\n",
        )?;
        assert!(matches!(
            load_workspace(ws_empty_exe.path(), None),
            Err(McpAppError::Config(_))
        ));

        let ws_zero_timeout = TempWorkspace::new("zero_auditor_timeout")?;
        std::fs::write(
            ws_zero_timeout.path().join("siftrun.toml"),
            "config_version = 1\nworkspace_id = \"lab\"\n\n[auditor]\nkind = \"manusift\"\ntimeout_ms = 0\n",
        )?;
        assert!(matches!(
            load_workspace(ws_zero_timeout.path(), None),
            Err(McpAppError::Config(_))
        ));

        let ws_unknown_field = TempWorkspace::new("unknown_auditor_field")?;
        std::fs::write(
            ws_unknown_field.path().join("siftrun.toml"),
            "config_version = 1\nworkspace_id = \"lab\"\n\n[auditor]\nkind = \"noop\"\nunknown_key = true\n",
        )?;
        assert!(matches!(
            load_workspace(ws_unknown_field.path(), None),
            Err(McpAppError::Config(_))
        ));

        let combined_raw = "config_version = 1\n\
             workspace_id = \"gpu_audit_lab\"\n\n\
             [ssh_profiles.gpu01]\n\
             host = \"10.0.0.5\"\n\
             port = 2222\n\
             user = \"researcher\"\n\
             key_path = \"/keys/id_ed25519\"\n\
             known_hosts_path = \"/keys/known_hosts\"\n\
             remote_workdir = \"/workspace\"\n\n\
             [auditor]\n\
             kind = \"manusift\"\n\
             executable = \"python\"\n\
             timeout_ms = 5000\n";
        let combined: McpFileConfig = toml::from_str(combined_raw)?;
        combined.workspace.validate()?;
        assert!(combined.workspace.ssh_profiles.contains_key("gpu01"));
        assert_eq!(
            combined
                .auditor
                .as_ref()
                .and_then(|sec| sec.kind.as_deref()),
            Some("manusift")
        );
        Ok(())
    }

    #[test]
    fn resolves_auditor_dir_between_venv_python_and_uv() -> Result<(), Box<dyn Error>> {
        let ws = TempWorkspace::new("auditor_dir_res")?;
        let no_venv_dir = ws.path().join("no_venv_repo");
        std::fs::create_dir_all(&no_venv_dir)?;

        let (uv_exe, uv_args) = resolve_auditor_dir_command(&no_venv_dir);
        assert_eq!(uv_exe, PathBuf::from("uv"));
        assert_eq!(
            uv_args,
            vec![
                "run".to_owned(),
                "--directory".to_owned(),
                no_venv_dir.to_string_lossy().into_owned(),
                "--no-sync".to_owned(),
                "python".to_owned(),
                "-m".to_owned(),
                MANUSIFT_WORKER_ENTRY_MODULE.to_owned(),
            ]
        );

        let with_venv_dir = ws.path().join("with_venv_repo");
        let venv_python = if cfg!(windows) {
            with_venv_dir
                .join(".venv")
                .join("Scripts")
                .join("python.exe")
        } else {
            with_venv_dir.join(".venv").join("bin").join("python")
        };
        if let Some(parent) = venv_python.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&venv_python, b"fake")?;

        let (py_exe, py_args) = resolve_auditor_dir_command(&with_venv_dir);
        assert_eq!(py_exe, venv_python);
        assert_eq!(
            py_args,
            vec!["-m".to_owned(), MANUSIFT_WORKER_ENTRY_MODULE.to_owned()]
        );
        Ok(())
    }

    #[test]
    fn auditor_precedence_is_cli_over_env_over_toml_over_default() -> Result<(), Box<dyn Error>> {
        let ws = TempWorkspace::new("precedence")?;
        let repo_a = ws.path().join("repo_a");
        let repo_b = ws.path().join("repo_b");
        std::fs::create_dir_all(&repo_a)?;
        std::fs::create_dir_all(&repo_b)?;

        let file_cfg = AuditorFileConfig {
            kind: Some("manusift".to_owned()),
            executable: Some(PathBuf::from("/toml/python")),
            dir: None,
            prefix_args: Some(vec![
                "-m".to_owned(),
                MANUSIFT_WORKER_ENTRY_MODULE.to_owned(),
            ]),
            timeout_ms: Some(8_000),
        };

        let env_overrides = AuditorOverrides {
            cli: AuditorLayerOverrides::default(),
            env: AuditorLayerOverrides {
                kind: Some("manusift".to_owned()),
                executable: None,
                dir: Some(repo_a.clone()),
            },
        };
        let from_env = resolve_external_auditor_config(ws.path(), Some(&file_cfg), &env_overrides)?;
        let env_adapter = from_env
            .to_manusift_adapter_config()
            .ok_or("expected env adapter config")?;
        assert_eq!(env_adapter.executable, PathBuf::from("uv"));
        assert!(
            env_adapter
                .prefix_args
                .contains(&repo_a.to_string_lossy().into_owned())
        );
        assert_eq!(from_env.timeout_ms, Some(8_000));

        let cli_bin_overrides = AuditorOverrides {
            cli: AuditorLayerOverrides {
                kind: Some("manusift".to_owned()),
                executable: Some(PathBuf::from("/cli/python")),
                dir: Some(repo_b.clone()),
            },
            env: env_overrides.env.clone(),
        };
        let from_cli_bin =
            resolve_external_auditor_config(ws.path(), Some(&file_cfg), &cli_bin_overrides)?;
        let cli_adapter = from_cli_bin
            .to_manusift_adapter_config()
            .ok_or("expected cli adapter config")?;
        assert_eq!(cli_adapter.executable, PathBuf::from("/cli/python"));

        let cli_noop_overrides = AuditorOverrides {
            cli: AuditorLayerOverrides {
                kind: Some("noop".to_owned()),
                executable: None,
                dir: None,
            },
            env: env_overrides.env,
        };
        let from_cli_noop =
            resolve_external_auditor_config(ws.path(), Some(&file_cfg), &cli_noop_overrides)?;
        assert_eq!(from_cli_noop.kind, ExternalAuditorKind::Noop);
        assert!(from_cli_noop.to_manusift_adapter_config().is_none());

        let invalid_cli = AuditorOverrides {
            cli: AuditorLayerOverrides {
                kind: Some("unsupported".to_owned()),
                executable: None,
                dir: None,
            },
            env: AuditorLayerOverrides::default(),
        };
        assert!(matches!(
            resolve_external_auditor_config(ws.path(), None, &invalid_cli),
            Err(McpAppError::Config(_))
        ));
        Ok(())
    }

    #[test]
    fn autoinfers_manusift_from_target_overrides_and_respects_explicit_noop()
    -> Result<(), Box<dyn Error>> {
        use std::ffi::OsString;

        use crate::cli::{
            CliOptions, ENV_SIFTRUN_AUDITOR_DIR, ENV_SIFTRUN_AUDITOR_KIND,
            resolve_auditor_overrides_with_env,
        };

        let ws = TempWorkspace::new("autoinfer")?;
        let repo_dir = ws.path().join("manusift_repo");
        std::fs::create_dir_all(&repo_dir)?;

        let absent =
            resolve_external_auditor_config(ws.path(), None, &AuditorOverrides::default())?;
        assert_eq!(absent.kind, ExternalAuditorKind::Noop);
        assert!(absent.to_manusift_adapter_config().is_none());

        let cli_dir_only = AuditorOverrides {
            cli: AuditorLayerOverrides {
                kind: None,
                executable: None,
                dir: Some(repo_dir.clone()),
            },
            env: AuditorLayerOverrides::default(),
        };
        let from_cli_dir = resolve_external_auditor_config(ws.path(), None, &cli_dir_only)?;
        assert_eq!(from_cli_dir.kind, ExternalAuditorKind::ManuSift);
        let cli_dir_adapter = from_cli_dir
            .to_manusift_adapter_config()
            .ok_or("expected adapter config for --auditor-dir")?;
        assert_eq!(cli_dir_adapter.executable, PathBuf::from("uv"));
        assert!(
            cli_dir_adapter
                .prefix_args
                .contains(&repo_dir.to_string_lossy().into_owned())
        );

        let cli_bin_only = AuditorOverrides {
            cli: AuditorLayerOverrides {
                kind: None,
                executable: Some(PathBuf::from("/opt/manusift/python")),
                dir: None,
            },
            env: AuditorLayerOverrides::default(),
        };
        let from_cli_bin = resolve_external_auditor_config(ws.path(), None, &cli_bin_only)?;
        assert_eq!(from_cli_bin.kind, ExternalAuditorKind::ManuSift);
        let cli_bin_adapter = from_cli_bin
            .to_manusift_adapter_config()
            .ok_or("expected adapter config for --auditor-bin")?;
        assert_eq!(
            cli_bin_adapter.executable,
            PathBuf::from("/opt/manusift/python")
        );

        let env_dir_overrides =
            resolve_auditor_overrides_with_env(&CliOptions::default(), |key| match key {
                ENV_SIFTRUN_AUDITOR_DIR => Some(repo_dir.as_os_str().to_os_string()),
                _ => None,
            })?;
        let from_env_dir = resolve_external_auditor_config(ws.path(), None, &env_dir_overrides)?;
        assert_eq!(from_env_dir.kind, ExternalAuditorKind::ManuSift);
        assert!(from_env_dir.to_manusift_adapter_config().is_some());

        let ws_toml_dir = TempWorkspace::new("autoinfer_toml_dir")?;
        let toml_repo = ws_toml_dir.path().join("local_manusift");
        std::fs::create_dir_all(&toml_repo)?;
        std::fs::write(
            ws_toml_dir.path().join("siftrun.toml"),
            "config_version = 1\nworkspace_id = \"toml_dir_lab\"\n\n[auditor]\ndir = \"local_manusift\"\n",
        )?;
        let loaded_toml_dir = load_workspace(ws_toml_dir.path(), None)?;
        assert_eq!(loaded_toml_dir.auditor.kind, ExternalAuditorKind::ManuSift);
        assert!(
            loaded_toml_dir
                .auditor
                .to_manusift_adapter_config()
                .is_some()
        );

        let ws_toml_bin = TempWorkspace::new("autoinfer_toml_bin")?;
        std::fs::write(
            ws_toml_bin.path().join("siftrun.toml"),
            "config_version = 1\nworkspace_id = \"toml_bin_lab\"\n\n[auditor]\nexecutable = \"/opt/toml/python\"\n",
        )?;
        let loaded_toml_bin = load_workspace(ws_toml_bin.path(), None)?;
        assert_eq!(loaded_toml_bin.auditor.kind, ExternalAuditorKind::ManuSift);
        let toml_bin_adapter = loaded_toml_bin
            .auditor
            .to_manusift_adapter_config()
            .ok_or("expected adapter config for toml executable")?;
        assert_eq!(
            toml_bin_adapter.executable,
            PathBuf::from("/opt/toml/python")
        );

        let cli_noop_with_dir = AuditorOverrides {
            cli: AuditorLayerOverrides {
                kind: Some("noop".to_owned()),
                executable: Some(PathBuf::from("/cli/python")),
                dir: Some(repo_dir.clone()),
            },
            env: env_dir_overrides.env.clone(),
        };
        let from_cli_noop = resolve_external_auditor_config(ws.path(), None, &cli_noop_with_dir)?;
        assert_eq!(from_cli_noop.kind, ExternalAuditorKind::Noop);
        assert!(from_cli_noop.to_manusift_adapter_config().is_none());

        let env_noop_overrides = resolve_auditor_overrides_with_env(
            &CliOptions {
                workspace: None,
                config: None,
                auditor_kind: None,
                auditor_bin: None,
                auditor_dir: Some(repo_dir.clone()),
            },
            |key| match key {
                ENV_SIFTRUN_AUDITOR_KIND => Some(OsString::from("noop")),
                ENV_SIFTRUN_AUDITOR_DIR => Some(repo_dir.as_os_str().to_os_string()),
                _ => None,
            },
        )?;
        let from_env_noop = resolve_external_auditor_config(ws.path(), None, &env_noop_overrides)?;
        assert_eq!(from_env_noop.kind, ExternalAuditorKind::Noop);
        assert!(from_env_noop.to_manusift_adapter_config().is_none());

        let ws_toml_noop = TempWorkspace::new("autoinfer_toml_noop")?;
        std::fs::write(
            ws_toml_noop.path().join("siftrun.toml"),
            "config_version = 1\nworkspace_id = \"toml_noop_lab\"\n\n[auditor]\nkind = \"noop\"\nexecutable = \"/opt/toml/python\"\ndir = \"local_manusift\"\n",
        )?;
        let loaded_toml_noop = load_workspace(ws_toml_noop.path(), None)?;
        assert_eq!(loaded_toml_noop.auditor.kind, ExternalAuditorKind::Noop);
        assert!(
            loaded_toml_noop
                .auditor
                .to_manusift_adapter_config()
                .is_none()
        );
        let loaded_toml_noop_with_cli_dir =
            load_workspace_with_overrides(ws_toml_noop.path(), None, &cli_dir_only)?;
        assert_eq!(
            loaded_toml_noop_with_cli_dir.auditor.kind,
            ExternalAuditorKind::Noop
        );
        assert!(
            loaded_toml_noop_with_cli_dir
                .auditor
                .to_manusift_adapter_config()
                .is_none()
        );
        Ok(())
    }
}
