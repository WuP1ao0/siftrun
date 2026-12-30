use std::collections::BTreeMap;

use rmcp::handler::server::common::schema_for_input;
use rmcp::model::{Tool, ToolAnnotations};
use schemars::JsonSchema;
use serde::Deserialize;
use siftrun_core::{
    ControlAction, CoreError, ExecTargetSpec, ExpControlInput, ExpSubmitInput, ExperimentId,
    LogAndMetricsInput, LogQueryMode, LogStream, WorkspaceStatusInput,
};

use crate::McpAppError;

pub const TOOL_WORKSPACE_STATUS: &str = "workspace_status";
pub const TOOL_EXP_SUBMIT: &str = "exp_submit";
pub const TOOL_EXP_CONTROL: &str = "exp_control";
pub const TOOL_LOG_AND_METRICS: &str = "log_and_metrics";

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct WorkspaceStatusArgs {
    #[serde(default)]
    #[schemars(
        description = "Maximum number of recent experiments to return (default 5, range 1..=20)."
    )]
    pub recent_limit: Option<u32>,
}

impl From<WorkspaceStatusArgs> for WorkspaceStatusInput {
    fn from(args: WorkspaceStatusArgs) -> Self {
        Self {
            recent_limit: args.recent_limit,
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExecTargetSpecArgs {
    #[schemars(description = "Run command locally within the workspace root.")]
    Local,
    #[schemars(description = "Run command on a remote host defined in siftrun.toml ssh_profiles.")]
    Ssh {
        #[schemars(description = "Name of the configured SSH profile in siftrun.toml.")]
        profile: String,
    },
}

impl From<ExecTargetSpecArgs> for ExecTargetSpec {
    fn from(args: ExecTargetSpecArgs) -> Self {
        match args {
            ExecTargetSpecArgs::Local => Self::Local,
            ExecTargetSpecArgs::Ssh { profile } => Self::Ssh { profile },
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct ExpSubmitArgs {
    #[schemars(description = "Human-readable experiment name (1..=128 characters).")]
    pub name: String,
    #[schemars(
        description = "Non-empty argv array executed directly without shell interpolation."
    )]
    pub command: Vec<String>,
    #[serde(default)]
    #[schemars(
        description = "Working directory relative to workspace root; parent traversal and absolute paths are denied."
    )]
    pub cwd_rel: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Optional extra environment variables (up to 32 entries, <= 1024 bytes each)."
    )]
    pub env: BTreeMap<String, String>,
    #[schemars(
        description = "Execution target specification ({kind: local} or {kind: ssh, profile: <name>})."
    )]
    pub target: ExecTargetSpecArgs,
    #[serde(default)]
    #[schemars(description = "Execution timeout in seconds (default 1800, range 1..=86400).")]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    #[schemars(
        description = "Whether to run deterministic pre-submit paper audit (default true)."
    )]
    pub run_audit: Option<bool>,
    #[serde(default)]
    #[schemars(
        description = "Optional deduplication key returning the existing experiment when repeated."
    )]
    pub idempotency_key: Option<String>,
}

impl From<ExpSubmitArgs> for ExpSubmitInput {
    fn from(args: ExpSubmitArgs) -> Self {
        Self {
            name: args.name,
            command: args.command,
            cwd_rel: args.cwd_rel,
            env: args.env,
            target: args.target.into(),
            timeout_secs: args.timeout_secs,
            run_audit: args.run_audit,
            idempotency_key: args.idempotency_key,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ControlActionArgs {
    #[schemars(description = "Read current status, exit code, and latest audit summary.")]
    Status,
    #[schemars(description = "Cancel a queued or running experiment.")]
    Cancel,
    #[schemars(
        description = "Spawn a new experiment derived from a failed, cancelled, orphaned, or timed_out run."
    )]
    Retry,
    #[schemars(
        description = "Mark stale running experiments not owned by this runtime as orphaned."
    )]
    RecoverOrphans,
}

impl From<ControlActionArgs> for ControlAction {
    fn from(args: ControlActionArgs) -> Self {
        match args {
            ControlActionArgs::Status => Self::Status,
            ControlActionArgs::Cancel => Self::Cancel,
            ControlActionArgs::Retry => Self::Retry,
            ControlActionArgs::RecoverOrphans => Self::RecoverOrphans,
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct ExpControlArgs {
    #[schemars(
        description = "Control operation to execute: status, cancel, retry, or recover_orphans."
    )]
    pub action: ControlActionArgs,
    #[serde(default)]
    #[schemars(
        description = "Target experiment identifier (required for status, cancel, and retry; optional for recover_orphans)."
    )]
    pub exp_id: Option<String>,
    #[serde(default)]
    #[schemars(description = "Optional audit reason string (up to 256 characters).")]
    pub reason: Option<String>,
}

impl TryFrom<ExpControlArgs> for ExpControlInput {
    type Error = CoreError;

    fn try_from(args: ExpControlArgs) -> Result<Self, Self::Error> {
        let exp_id = match args.exp_id {
            Some(raw) => Some(ExperimentId::new(raw)?),
            None => None,
        };
        Ok(Self {
            action: args.action.into(),
            exp_id,
            reason: args.reason,
        })
    }
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LogQueryModeArgs {
    #[schemars(description = "Return compacted log summary lines and extracted metrics.")]
    Summary,
    #[schemars(description = "Run FTS5 full-text search over compacted experiment logs.")]
    Search,
    #[schemars(description = "Return trailing compacted log lines.")]
    Tail,
    #[schemars(description = "Return extracted structured metrics and anomaly flags.")]
    Metrics,
}

impl From<LogQueryModeArgs> for LogQueryMode {
    fn from(args: LogQueryModeArgs) -> Self {
        match args {
            LogQueryModeArgs::Summary => Self::Summary,
            LogQueryModeArgs::Search => Self::Search,
            LogQueryModeArgs::Tail => Self::Tail,
            LogQueryModeArgs::Metrics => Self::Metrics,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LogStreamArgs {
    #[schemars(description = "Standard output stream.")]
    Stdout,
    #[schemars(description = "Standard error stream.")]
    Stderr,
}

impl From<LogStreamArgs> for LogStream {
    fn from(args: LogStreamArgs) -> Self {
        match args {
            LogStreamArgs::Stdout => Self::Stdout,
            LogStreamArgs::Stderr => Self::Stderr,
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct LogAndMetricsArgs {
    #[schemars(description = "Target experiment identifier.")]
    pub exp_id: String,
    #[schemars(description = "Query mode: summary, search, tail, or metrics.")]
    pub mode: LogQueryModeArgs,
    #[serde(default)]
    #[schemars(description = "FTS5 search phrase (required when mode is search).")]
    pub query: Option<String>,
    #[serde(default)]
    #[schemars(description = "Optional stream filter (stdout or stderr).")]
    pub stream: Option<LogStreamArgs>,
    #[serde(default)]
    #[schemars(description = "Optional metric name whitelist for summary or metrics modes.")]
    pub metric_names: Option<Vec<String>>,
    #[serde(default)]
    #[schemars(description = "Opaque pagination cursor in seq:<u64> format.")]
    pub cursor: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Maximum number of lines or metric points to return (default 20, max 100)."
    )]
    pub limit: Option<u32>,
}

impl TryFrom<LogAndMetricsArgs> for LogAndMetricsInput {
    type Error = CoreError;

    fn try_from(args: LogAndMetricsArgs) -> Result<Self, Self::Error> {
        Ok(Self {
            exp_id: ExperimentId::new(args.exp_id)?,
            mode: args.mode.into(),
            query: args.query,
            stream: args.stream.map(Into::into),
            metric_names: args.metric_names,
            cursor: args.cursor,
            limit: args.limit,
        })
    }
}

pub fn build_tool_catalog() -> Result<Vec<Tool>, McpAppError> {
    let workspace_status_schema =
        schema_for_input::<WorkspaceStatusArgs>().map_err(McpAppError::Schema)?;
    let exp_submit_schema = schema_for_input::<ExpSubmitArgs>().map_err(McpAppError::Schema)?;
    let exp_control_schema = schema_for_input::<ExpControlArgs>().map_err(McpAppError::Schema)?;
    let log_and_metrics_schema =
        schema_for_input::<LogAndMetricsArgs>().map_err(McpAppError::Schema)?;

    let workspace_status_tool = Tool::new(
        TOOL_WORKSPACE_STATUS,
        "Inspect workspace health, schema versions, experiment status counts, auditor availability, and recent experiments.",
        workspace_status_schema,
    )
    .with_annotations(
        ToolAnnotations::new()
            .read_only(true)
            .idempotent(true)
            .destructive(false)
            .open_world(false),
    );

    let exp_submit_tool = Tool::new(
        TOOL_EXP_SUBMIT,
        "Submit a local or SSH experiment for asynchronous execution with optional idempotency deduplication and pre-submit audit.",
        exp_submit_schema,
    )
    .with_annotations(
        ToolAnnotations::new()
            .read_only(false)
            .idempotent(false)
            .destructive(false)
            .open_world(true),
    );

    let exp_control_tool = Tool::new(
        TOOL_EXP_CONTROL,
        "Inspect experiment status, cancel an active run, retry a terminal run, or recover stale orphaned runs.",
        exp_control_schema,
    )
    .with_annotations(
        ToolAnnotations::new()
            .read_only(false)
            .idempotent(false)
            .destructive(false)
            .open_world(false),
    );

    let log_and_metrics_tool = Tool::new(
        TOOL_LOG_AND_METRICS,
        "Query compacted experiment logs, FTS5 full-text search hits, tail lines, or extracted structured metrics.",
        log_and_metrics_schema,
    )
    .with_annotations(
        ToolAnnotations::new()
            .read_only(true)
            .idempotent(true)
            .destructive(false)
            .open_world(false),
    );

    Ok(vec![
        workspace_status_tool,
        exp_submit_tool,
        exp_control_tool,
        log_and_metrics_tool,
    ])
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    #[test]
    fn tool_catalog_exposes_four_frozen_tools_with_valid_object_schemas()
    -> Result<(), Box<dyn Error>> {
        let tools = build_tool_catalog()?;
        assert_eq!(tools.len(), 4);
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
        assert_eq!(
            names,
            vec![
                TOOL_WORKSPACE_STATUS,
                TOOL_EXP_SUBMIT,
                TOOL_EXP_CONTROL,
                TOOL_LOG_AND_METRICS,
            ]
        );
        for tool in &tools {
            assert_eq!(
                tool.input_schema.get("type"),
                Some(&serde_json::json!("object"))
            );
            assert!(tool.annotations.is_some());
        }
        Ok(())
    }

    #[test]
    fn invalid_experiment_id_maps_to_path_traversal_denied() {
        let args = ExpControlArgs {
            action: ControlActionArgs::Status,
            exp_id: Some("../secret".to_owned()),
            reason: None,
        };
        let err = ExpControlInput::try_from(args).err();
        assert_eq!(
            err.map(|e| e.code()),
            Some(siftrun_core::ErrorCode::PathTraversalDenied)
        );
    }
}
