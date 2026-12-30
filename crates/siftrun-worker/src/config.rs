use std::path::PathBuf;

use siftrun_core::{CoreError, WorkspaceConfig};

pub const DEFAULT_AUDIT_TIMEOUT_MS: u64 = 10_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerConfig {
    pub workspace_root: PathBuf,
    pub workspace: WorkspaceConfig,
    pub audit_timeout_ms: u64,
}

impl WorkerConfig {
    pub fn from_workspace(workspace_root: PathBuf, workspace: WorkspaceConfig) -> Self {
        Self {
            workspace_root,
            workspace,
            audit_timeout_ms: DEFAULT_AUDIT_TIMEOUT_MS,
        }
    }

    pub fn with_audit_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.audit_timeout_ms = timeout_secs.saturating_mul(1_000);
        self
    }

    pub fn with_audit_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.audit_timeout_ms = timeout_ms;
        self
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        self.workspace.validate()?;
        if self.audit_timeout_ms == 0 {
            return Err(CoreError::InvalidInput(
                "audit_timeout_ms must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }
}
