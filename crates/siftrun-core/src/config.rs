use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::constants::{CONFIG_SCHEMA_VERSION, DEFAULT_TIMEOUT_SECS};
use crate::error::CoreError;
use crate::ids::{WorkspaceId, validate_relative_path, validate_timeout_secs};

fn default_ssh_port() -> u16 {
    22
}

fn default_db_rel_path() -> String {
    ".siftrun/state.sqlite3".to_owned()
}

fn default_artifacts_rel_dir() -> String {
    ".siftrun/artifacts".to_owned()
}

fn default_timeout_secs() -> u64 {
    DEFAULT_TIMEOUT_SECS
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SshProfileConfig {
    pub host: String,
    #[serde(default = "default_ssh_port")]
    pub port: u16,
    pub user: String,
    pub key_path: PathBuf,
    pub known_hosts_path: PathBuf,
    pub remote_workdir: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WorkspaceConfig {
    pub config_version: u32,
    pub workspace_id: WorkspaceId,
    #[serde(default = "default_db_rel_path")]
    pub db_rel_path: String,
    #[serde(default = "default_artifacts_rel_dir")]
    pub artifacts_rel_dir: String,
    #[serde(default = "default_timeout_secs")]
    pub default_timeout_secs: u64,
    #[serde(default)]
    pub require_audit: bool,
    #[serde(default)]
    pub ssh_profiles: BTreeMap<String, SshProfileConfig>,
}

impl WorkspaceConfig {
    pub fn default_for_workspace(workspace_id: WorkspaceId) -> Self {
        Self {
            config_version: CONFIG_SCHEMA_VERSION,
            workspace_id,
            db_rel_path: default_db_rel_path(),
            artifacts_rel_dir: default_artifacts_rel_dir(),
            default_timeout_secs: DEFAULT_TIMEOUT_SECS,
            require_audit: false,
            ssh_profiles: BTreeMap::new(),
        }
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.config_version != CONFIG_SCHEMA_VERSION {
            return Err(CoreError::InvalidInput(format!(
                "unsupported config_version {}, expected {CONFIG_SCHEMA_VERSION}",
                self.config_version
            )));
        }
        validate_relative_path(&self.db_rel_path)?;
        validate_relative_path(&self.artifacts_rel_dir)?;
        validate_timeout_secs(self.default_timeout_secs)?;
        for (name, profile) in &self.ssh_profiles {
            if name.trim().is_empty()
                || profile.host.trim().is_empty()
                || profile.user.trim().is_empty()
                || profile.port == 0
                || profile.remote_workdir.trim().is_empty()
            {
                return Err(CoreError::InvalidInput(format!(
                    "invalid ssh profile configuration: {name}"
                )));
            }
        }
        Ok(())
    }
}
