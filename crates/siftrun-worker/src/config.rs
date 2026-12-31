use std::path::PathBuf;

use siftrun_core::{CoreError, WorkspaceConfig};

pub const DEFAULT_AUDIT_TIMEOUT_MS: u64 = 10_000;
pub const DEFAULT_STREAM_FLUSH_BYTES: usize = 65_536;
pub const DEFAULT_STREAM_FLUSH_INTERVAL_MS: u64 = 200;
pub const DEFAULT_MAX_RAW_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;
const MIN_MAX_RAW_ARTIFACT_BYTES: u64 = 1_024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerConfig {
    pub workspace_root: PathBuf,
    pub workspace: WorkspaceConfig,
    pub audit_timeout_ms: u64,
    pub stream_flush_bytes: usize,
    pub stream_flush_interval_ms: u64,
    pub max_raw_artifact_bytes: u64,
}

impl WorkerConfig {
    pub fn from_workspace(workspace_root: PathBuf, workspace: WorkspaceConfig) -> Self {
        Self {
            workspace_root,
            workspace,
            audit_timeout_ms: DEFAULT_AUDIT_TIMEOUT_MS,
            stream_flush_bytes: DEFAULT_STREAM_FLUSH_BYTES,
            stream_flush_interval_ms: DEFAULT_STREAM_FLUSH_INTERVAL_MS,
            max_raw_artifact_bytes: DEFAULT_MAX_RAW_ARTIFACT_BYTES,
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

    pub fn with_stream_flush_bytes(mut self, flush_bytes: usize) -> Self {
        self.stream_flush_bytes = flush_bytes;
        self
    }

    pub fn with_stream_flush_interval_ms(mut self, interval_ms: u64) -> Self {
        self.stream_flush_interval_ms = interval_ms;
        self
    }

    pub fn with_max_raw_artifact_bytes(mut self, bytes: u64) -> Self {
        self.max_raw_artifact_bytes = bytes;
        self
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        self.workspace.validate()?;
        if self.audit_timeout_ms == 0 {
            return Err(CoreError::InvalidInput(
                "audit_timeout_ms must be greater than zero".to_owned(),
            ));
        }
        if self.stream_flush_bytes == 0 {
            return Err(CoreError::InvalidInput(
                "stream_flush_bytes must be greater than zero".to_owned(),
            ));
        }
        if self.stream_flush_interval_ms == 0 {
            return Err(CoreError::InvalidInput(
                "stream_flush_interval_ms must be greater than zero".to_owned(),
            ));
        }
        if self.max_raw_artifact_bytes < MIN_MAX_RAW_ARTIFACT_BYTES {
            return Err(CoreError::InvalidInput(format!(
                "max_raw_artifact_bytes must be at least {MIN_MAX_RAW_ARTIFACT_BYTES}"
            )));
        }
        Ok(())
    }
}
