use std::collections::BTreeMap;
use std::sync::Arc;

use rmcp::handler::server::common::schema_for_input;
use rmcp::model::{JsonObject, Tool, ToolAnnotations};
use schemars::JsonSchema;
use serde::Deserialize;
use siftrun_core::{
    CaptureArtifactsSpec, ControlAction, CoreError, DEFAULT_GUARD_NAN_PATIENCE,
    DEFAULT_GUARD_PATIENCE_STEPS, DEFAULT_GUARD_PLATEAU_EPSILON, EarlyStopGuard, ExecTargetSpec,
    ExpControlInput, ExpSubmitInput, ExperimentId, GpuPolicy, GuardGoal, LogAndMetricsInput,
    LogQueryMode, LogStream, WorkspaceStatusInput,
};

use crate::McpAppError;

pub const TOOL_WORKSPACE_STATUS: &str = "workspace_status";
pub const TOOL_EXP_SUBMIT: &str = "exp_submit";
pub const TOOL_EXP_CONTROL: &str = "exp_control";
pub const TOOL_LOG_AND_METRICS: &str = "log_and_metrics";
pub const MAX_TOOLS_LIST_BYTES: usize = 5200;

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct WorkspaceStatusArgs {
    #[serde(default)]
    #[schemars(description = "Recent (1..=20, def 5).")]
    pub recent_limit: Option<u32>,
    #[serde(default)]
    #[schemars(description = "Include cached Python/PyTorch/CUDA env snapshot once.")]
    pub include_runtime_env: Option<bool>,
    #[serde(default)]
    #[schemars(description = "Artifact tree.")]
    pub include_artifacts_tree: Option<bool>,
    #[serde(default)]
    #[schemars(description = "<=800B compaction brief.")]
    pub include_repro_brief: Option<bool>,
    #[serde(default)]
    #[schemars(description = "Live GPU (2s cache).")]
    pub include_gpu_live: Option<bool>,
}

impl From<WorkspaceStatusArgs> for WorkspaceStatusInput {
    fn from(args: WorkspaceStatusArgs) -> Self {
        Self {
            recent_limit: args.recent_limit,
            include_runtime_env: args.include_runtime_env,
            include_artifacts_tree: args.include_artifacts_tree,
            include_repro_brief: args.include_repro_brief,
            include_gpu_live: args.include_gpu_live,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
#[schemars(inline)]
pub struct CaptureArtifactsArgs {
    #[serde(default)]
    #[schemars(description = "Glob filters.")]
    pub globs: Vec<String>,
    #[serde(default)]
    #[schemars(description = "Max entries (1..=20000).")]
    pub max_entries: Option<u32>,
}

impl From<CaptureArtifactsArgs> for CaptureArtifactsSpec {
    fn from(args: CaptureArtifactsArgs) -> Self {
        Self {
            globs: args.globs,
            max_entries: args.max_entries,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum GuardGoalArgs {
    Min,
    Max,
}

impl From<GuardGoalArgs> for GuardGoal {
    fn from(args: GuardGoalArgs) -> Self {
        match args {
            GuardGoalArgs::Min => Self::Min,
            GuardGoalArgs::Max => Self::Max,
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[schemars(inline)]
pub struct EarlyStopGuardArgs {
    #[schemars(description = "Metric name.")]
    pub target_metric: String,
    #[schemars(description = "min or max.")]
    pub goal: GuardGoalArgs,
    #[schemars(description = "Threshold.")]
    pub threshold: f64,
    #[serde(default)]
    #[schemars(description = "Plateau steps.")]
    pub patience_steps: Option<u32>,
    #[serde(default)]
    #[schemars(description = "Plateau eps.")]
    pub plateau_epsilon: Option<f64>,
    #[serde(default)]
    #[schemars(description = "NaN cap.")]
    pub nan_patience: Option<u32>,
}

impl From<EarlyStopGuardArgs> for EarlyStopGuard {
    fn from(args: EarlyStopGuardArgs) -> Self {
        Self {
            target_metric: args.target_metric,
            goal: args.goal.into(),
            threshold: args.threshold,
            patience_steps: args.patience_steps.unwrap_or(DEFAULT_GUARD_PATIENCE_STEPS),
            plateau_epsilon: args
                .plateau_epsilon
                .unwrap_or(DEFAULT_GUARD_PLATEAU_EPSILON),
            nan_patience: args.nan_patience.unwrap_or(DEFAULT_GUARD_NAN_PATIENCE),
            min_warmup_steps: None,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[schemars(inline)]
pub enum ExecTargetSpecArgs {
    #[default]
    Local,
    Ssh {
        #[schemars(description = "SSH profile name.")]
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

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum GpuPolicyModeArgs {
    Auto,
    None,
    Pin,
    MinVramMb,
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[schemars(inline)]
pub struct GpuPolicyArgs {
    pub mode: GpuPolicyModeArgs,
    #[serde(default)]
    pub index: Option<u32>,
    #[serde(default)]
    pub mb: Option<u64>,
}

impl TryFrom<GpuPolicyArgs> for GpuPolicy {
    type Error = CoreError;

    fn try_from(args: GpuPolicyArgs) -> Result<Self, Self::Error> {
        match args.mode {
            GpuPolicyModeArgs::Auto => {
                if args.index.is_some() || args.mb.is_some() {
                    return Err(CoreError::InvalidInput(
                        "gpu_policy mode=auto does not accept index or mb".to_owned(),
                    ));
                }
                Ok(Self::Auto)
            }
            GpuPolicyModeArgs::None => {
                if args.index.is_some() || args.mb.is_some() {
                    return Err(CoreError::InvalidInput(
                        "gpu_policy mode=none does not accept index or mb".to_owned(),
                    ));
                }
                Ok(Self::None)
            }
            GpuPolicyModeArgs::Pin => {
                if args.mb.is_some() {
                    return Err(CoreError::InvalidInput(
                        "gpu_policy mode=pin does not accept mb".to_owned(),
                    ));
                }
                let index = args.index.ok_or_else(|| {
                    CoreError::InvalidInput("gpu_policy mode=pin requires index".to_owned())
                })?;
                Ok(Self::Pin { index })
            }
            GpuPolicyModeArgs::MinVramMb => {
                if args.index.is_some() {
                    return Err(CoreError::InvalidInput(
                        "gpu_policy mode=min_vram_mb does not accept index".to_owned(),
                    ));
                }
                let mb = args.mb.ok_or_else(|| {
                    CoreError::InvalidInput("gpu_policy mode=min_vram_mb requires mb".to_owned())
                })?;
                let policy = Self::MinVramMb { mb };
                policy.validate()?;
                Ok(policy)
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct ExpSubmitArgs {
    #[schemars(description = "Run name (1..=128).")]
    pub name: String,
    #[schemars(description = "Argv (no shell).")]
    pub command: Vec<String>,
    #[serde(default)]
    #[schemars(description = "Rel cwd.")]
    pub cwd_rel: Option<String>,
    #[serde(default)]
    #[schemars(description = "Extra env (<=32, <=1KB).")]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    #[schemars(description = "Target (default local) or ssh profile.")]
    pub target: ExecTargetSpecArgs,
    #[serde(default)]
    #[schemars(description = "Timeout sec (1..=86400).")]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    #[schemars(description = "Pre-submit audit.")]
    pub run_audit: Option<bool>,
    #[serde(default)]
    #[schemars(description = "Dedup key.")]
    pub idempotency_key: Option<String>,
    #[serde(default)]
    #[schemars(description = "Wait (0..=60; wait_secs<=45 safe) summary.")]
    pub wait_secs: Option<u64>,
    #[serde(default)]
    #[schemars(description = "Artifact capture.")]
    pub capture_artifacts: Option<CaptureArtifactsArgs>,
    #[serde(default)]
    #[schemars(description = "Early-stop guard.")]
    pub guard: Option<EarlyStopGuardArgs>,
    #[serde(default)]
    #[schemars(description = "GPU policy.")]
    pub gpu_policy: Option<GpuPolicyArgs>,
}

impl TryFrom<ExpSubmitArgs> for ExpSubmitInput {
    type Error = CoreError;

    fn try_from(args: ExpSubmitArgs) -> Result<Self, Self::Error> {
        let gpu_policy = match args.gpu_policy {
            Some(policy_args) => Some(GpuPolicy::try_from(policy_args)?),
            None => None,
        };
        Ok(Self {
            name: args.name,
            command: args.command,
            cwd_rel: args.cwd_rel,
            env: args.env,
            target: args.target.into(),
            timeout_secs: args.timeout_secs,
            run_audit: args.run_audit,
            idempotency_key: args.idempotency_key,
            wait_secs: args.wait_secs,
            capture_artifacts: args.capture_artifacts.map(Into::into),
            guard: args.guard.map(Into::into),
            gpu_policy,
        })
    }
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum ControlActionArgs {
    Status,
    Cancel,
    Retry,
    RecoverOrphans,
    #[serde(rename = "queue")]
    Queue,
}

impl From<ControlActionArgs> for ControlAction {
    fn from(args: ControlActionArgs) -> Self {
        match args {
            ControlActionArgs::Status => Self::Status,
            ControlActionArgs::Cancel => Self::Cancel,
            ControlActionArgs::Retry => Self::Retry,
            ControlActionArgs::RecoverOrphans => Self::RecoverOrphans,
            ControlActionArgs::Queue => Self::Queue,
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct ExpControlArgs {
    #[schemars(description = "Action.")]
    pub action: ControlActionArgs,
    #[serde(default)]
    #[schemars(description = "Exp ID.")]
    pub exp_id: Option<String>,
    #[serde(default)]
    #[schemars(description = "Reason (<=256).")]
    pub reason: Option<String>,
    #[serde(default)]
    #[schemars(description = "Wait (0..=60; wait_secs<=45 safe); terminal/cancel.")]
    pub wait_secs: Option<u64>,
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
            wait_secs: args.wait_secs,
        })
    }
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum LogQueryModeArgs {
    Summary,
    Search,
    Tail,
    Metrics,
    Artifacts,
    Compare,
}

impl From<LogQueryModeArgs> for LogQueryMode {
    fn from(args: LogQueryModeArgs) -> Self {
        match args {
            LogQueryModeArgs::Summary => Self::Summary,
            LogQueryModeArgs::Search => Self::Search,
            LogQueryModeArgs::Tail => Self::Tail,
            LogQueryModeArgs::Metrics => Self::Metrics,
            LogQueryModeArgs::Artifacts => Self::Artifacts,
            LogQueryModeArgs::Compare => Self::Compare,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum LogStreamArgs {
    Stdout,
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
    #[schemars(description = "Exp ID (baseline).")]
    pub exp_id: String,
    #[schemars(description = "summary, metrics, search, tail, artifacts, compare.")]
    pub mode: LogQueryModeArgs,
    #[serde(default)]
    #[schemars(description = "Search query.")]
    pub query: Option<String>,
    #[serde(default)]
    #[schemars(description = "Stream.")]
    pub stream: Option<LogStreamArgs>,
    #[serde(default)]
    #[schemars(description = "Metric names.")]
    pub metric_names: Option<Vec<String>>,
    #[serde(default)]
    #[schemars(description = "Opaque next_cursor.")]
    pub cursor: Option<String>,
    #[serde(default)]
    #[schemars(description = "Max (def 20, max 100).")]
    pub limit: Option<u32>,
    #[serde(default)]
    #[schemars(description = "Peer IDs (2..=8).")]
    pub compare_exp_ids: Option<Vec<String>>,
    #[serde(default)]
    #[schemars(description = "tfevents/wandb (<=4).")]
    pub external_runs: Option<Vec<String>>,
}

impl TryFrom<LogAndMetricsArgs> for LogAndMetricsInput {
    type Error = CoreError;

    fn try_from(args: LogAndMetricsArgs) -> Result<Self, Self::Error> {
        let compare_exp_ids = match args.compare_exp_ids {
            Some(raw_ids) => {
                let mut parsed = Vec::with_capacity(raw_ids.len());
                for raw in raw_ids {
                    parsed.push(ExperimentId::new(raw)?);
                }
                Some(parsed)
            }
            None => None,
        };
        Ok(Self {
            exp_id: ExperimentId::new(args.exp_id)?,
            mode: args.mode.into(),
            query: args.query,
            stream: args.stream.map(Into::into),
            metric_names: args.metric_names,
            cursor: args.cursor,
            limit: args.limit,
            compare_exp_ids,
            external_runs: args.external_runs,
        })
    }
}

pub fn compact_tool_schema(schema: &mut JsonObject) {
    schema.remove("$schema");
    schema.remove("title");
    if matches!(schema.get("default"), Some(serde_json::Value::Null)) {
        schema.remove("default");
    }
    if matches!(
        schema.get("format").and_then(serde_json::Value::as_str),
        Some("uint32" | "uint64" | "double")
    ) {
        schema.remove("format");
    }

    for (key, value) in schema.iter_mut() {
        match key.as_str() {
            "properties" | "$defs" | "definitions" => {
                if let serde_json::Value::Object(entries) = value {
                    for entry_schema in entries.values_mut() {
                        compact_schema_value(entry_schema);
                    }
                }
            }
            "oneOf" | "anyOf" | "allOf" | "prefixItems" => {
                if let serde_json::Value::Array(items) = value {
                    for item in items.iter_mut() {
                        compact_schema_value(item);
                    }
                }
            }
            "items" | "additionalProperties" | "not" | "if" | "then" | "else" => {
                compact_schema_value(value);
            }
            _ => {}
        }
    }
}

fn compact_schema_value(value: &mut serde_json::Value) {
    if let serde_json::Value::Object(obj) = value {
        compact_tool_schema(obj);
    }
}

fn compact_input_schema<T: JsonSchema + std::any::Any>() -> Result<Arc<JsonObject>, McpAppError> {
    let raw = schema_for_input::<T>().map_err(McpAppError::Schema)?;
    let mut compacted = (*raw).clone();
    compact_tool_schema(&mut compacted);
    Ok(Arc::new(compacted))
}

pub fn build_tool_catalog() -> Result<Vec<Tool>, McpAppError> {
    let workspace_status_schema = compact_input_schema::<WorkspaceStatusArgs>()?;
    let exp_submit_schema = compact_input_schema::<ExpSubmitArgs>()?;
    let exp_control_schema = compact_input_schema::<ExpControlArgs>()?;
    let log_and_metrics_schema = compact_input_schema::<LogAndMetricsArgs>()?;

    let workspace_status_tool = Tool::new(
        TOOL_WORKSPACE_STATUS,
        "Workspace health/counts/auditor; opt include_runtime_env/artifacts/brief/gpu_live.",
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
        "Submit local/SSH run (wait_secs<=45, gpu_policy, guard).",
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
        "Status/cancel/retry (wait_secs<=45), queue, recover.",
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
        "Logs/metrics/artifacts/compare (<=4KB); summary first.",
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

    use rmcp::model::ListToolsResult;
    use serde_json::{Value, json};

    use super::*;

    fn assert_no_schema_or_title_keys(schema: &serde_json::Map<String, Value>) {
        assert!(!schema.contains_key("$schema"));
        assert!(!schema.contains_key("title"));
        for (key, value) in schema {
            match key.as_str() {
                "properties" | "$defs" | "definitions" => {
                    if let Value::Object(entries) = value {
                        for entry in entries.values() {
                            if let Value::Object(obj) = entry {
                                assert_no_schema_or_title_keys(obj);
                            }
                        }
                    }
                }
                "oneOf" | "anyOf" | "allOf" | "prefixItems" => {
                    if let Value::Array(items) = value {
                        for item in items {
                            if let Value::Object(obj) = item {
                                assert_no_schema_or_title_keys(obj);
                            }
                        }
                    }
                }
                "items" | "additionalProperties" | "not" | "if" | "then" | "else" => {
                    if let Value::Object(obj) = value {
                        assert_no_schema_or_title_keys(obj);
                    }
                }
                _ => {}
            }
        }
    }

    #[test]
    fn tool_catalog_exposes_four_frozen_tools_with_lean_valid_schemas() -> Result<(), Box<dyn Error>>
    {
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
            assert_eq!(tool.input_schema.get("type"), Some(&json!("object")));
            assert!(
                tool.input_schema
                    .get("properties")
                    .is_some_and(Value::is_object)
            );
            assert!(tool.annotations.is_some());
            assert_no_schema_or_title_keys(&tool.input_schema);
        }

        let exp_control = tools
            .iter()
            .find(|t| t.name.as_ref() == TOOL_EXP_CONTROL)
            .ok_or("missing exp_control tool")?;
        let action_prop = &exp_control.input_schema["properties"]["action"];
        assert_eq!(
            action_prop.get("enum"),
            Some(&json!([
                "status",
                "cancel",
                "retry",
                "recover_orphans",
                "queue"
            ]))
        );
        assert!(action_prop.get("oneOf").is_none());
        let control_wait_prop = &exp_control.input_schema["properties"]["wait_secs"];
        assert_eq!(control_wait_prop.get("minimum"), Some(&json!(0)));
        assert!(
            control_wait_prop
                .get("description")
                .and_then(Value::as_str)
                .is_some_and(|d| d.contains("60")
                    && d.contains("wait_secs<=45")
                    && d.contains("terminal/cancel"))
        );
        assert!(
            control_wait_prop
                .get("type")
                .and_then(Value::as_array)
                .is_some_and(|types| types.contains(&json!("integer")))
        );
        let control_required = exp_control
            .input_schema
            .get("required")
            .and_then(Value::as_array);
        assert!(control_required.is_none_or(|req| !req.contains(&json!("wait_secs"))));

        let log_and_metrics = tools
            .iter()
            .find(|t| t.name.as_ref() == TOOL_LOG_AND_METRICS)
            .ok_or("missing log_and_metrics tool")?;
        let mode_prop = &log_and_metrics.input_schema["properties"]["mode"];
        assert_eq!(
            mode_prop.get("enum"),
            Some(&json!([
                "summary",
                "search",
                "tail",
                "metrics",
                "artifacts",
                "compare"
            ]))
        );
        assert!(mode_prop.get("oneOf").is_none());

        for field_name in ["compare_exp_ids", "external_runs"] {
            let prop = &log_and_metrics.input_schema["properties"][field_name];
            let desc = prop
                .get("description")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("missing description for {field_name}"))?;
            assert!(
                desc.len() <= 60,
                "{field_name} description exceeded 60 chars: {desc}"
            );
        }

        let stream_prop = &log_and_metrics.input_schema["properties"]["stream"];
        let stream_enum = stream_prop
            .get("enum")
            .and_then(Value::as_array)
            .ok_or("stream property missing flat enum array")?;
        assert!(stream_enum.contains(&json!("stdout")));
        assert!(stream_enum.contains(&json!("stderr")));
        assert!(stream_prop.get("oneOf").is_none());

        let cursor_prop = &log_and_metrics.input_schema["properties"]["cursor"];
        assert_eq!(
            cursor_prop.get("description"),
            Some(&json!("Opaque next_cursor."))
        );

        let exp_submit = tools
            .iter()
            .find(|t| t.name.as_ref() == TOOL_EXP_SUBMIT)
            .ok_or("missing exp_submit tool")?;
        let exp_submit_desc = exp_submit
            .description
            .as_deref()
            .ok_or("missing exp_submit description")?;
        assert!(
            exp_submit_desc.contains("wait_secs<=45"),
            "exp_submit description missing wait_secs<=45: {exp_submit_desc}"
        );
        let exp_control_desc = exp_control
            .description
            .as_deref()
            .ok_or("missing exp_control description")?;
        assert!(
            exp_control_desc.contains("wait_secs<=45"),
            "exp_control description missing wait_secs<=45: {exp_control_desc}"
        );
        let workspace_status_desc = tools
            .iter()
            .find(|t| t.name.as_ref() == TOOL_WORKSPACE_STATUS)
            .and_then(|t| t.description.as_deref())
            .ok_or("missing workspace_status description")?;
        assert!(
            workspace_status_desc.contains("include_runtime_env"),
            "workspace_status description missing include_runtime_env: {workspace_status_desc}"
        );
        let workspace_status_tool = tools
            .iter()
            .find(|t| t.name.as_ref() == TOOL_WORKSPACE_STATUS)
            .ok_or("missing workspace_status tool")?;
        let status_runtime_prop =
            &workspace_status_tool.input_schema["properties"]["include_runtime_env"];
        assert!(
            status_runtime_prop
                .get("description")
                .and_then(Value::as_str)
                .is_some_and(|d| d.contains("Include cached Python/PyTorch/CUDA env snapshot once"))
        );
        let tree_prop = &workspace_status_tool.input_schema["properties"]["include_artifacts_tree"];
        let tree_desc = tree_prop
            .get("description")
            .and_then(Value::as_str)
            .ok_or("include_artifacts_tree missing description")?;
        assert!(tree_desc.len() <= 60);
        assert!(
            tree_prop
                .get("type")
                .and_then(Value::as_array)
                .is_some_and(|types| types.contains(&json!("boolean")))
        );
        let brief_prop = &workspace_status_tool.input_schema["properties"]["include_repro_brief"];
        let brief_desc = brief_prop
            .get("description")
            .and_then(Value::as_str)
            .ok_or("include_repro_brief missing description")?;
        assert!(brief_desc.contains("compaction brief"));
        assert!(brief_desc.len() <= 60);
        assert!(
            brief_prop
                .get("type")
                .and_then(Value::as_array)
                .is_some_and(|types| types.contains(&json!("boolean")))
        );
        let capture_prop = &exp_submit.input_schema["properties"]["capture_artifacts"];
        let capture_desc = capture_prop
            .get("description")
            .and_then(Value::as_str)
            .ok_or("capture_artifacts missing description")?;
        assert!(capture_desc.len() <= 60);
        assert!(exp_submit.input_schema.get("$defs").is_none());
        let capture_props = capture_prop
            .get("properties")
            .and_then(Value::as_object)
            .ok_or("capture_artifacts missing inline properties")?;
        for (name, prop) in [
            ("globs", &capture_props["globs"]),
            ("max_entries", &capture_props["max_entries"]),
        ] {
            let desc = prop
                .get("description")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("missing description for {name}"))?;
            assert!(desc.len() <= 60);
        }
        let target_prop = &exp_submit.input_schema["properties"]["target"];
        assert_eq!(
            target_prop.get("description"),
            Some(&json!("Target (default local) or ssh profile."))
        );
        let target_variants = target_prop["oneOf"]
            .as_array()
            .ok_or("exp_submit target missing oneOf variants")?;
        assert_eq!(target_variants.len(), 2);
        assert_eq!(
            target_variants[0]["properties"]["kind"]["const"],
            json!("local")
        );
        assert_eq!(
            target_variants[1]["properties"]["kind"]["const"],
            json!("ssh")
        );
        let submit_wait_prop = &exp_submit.input_schema["properties"]["wait_secs"];
        assert_eq!(submit_wait_prop.get("minimum"), Some(&json!(0)));
        assert!(
            submit_wait_prop
                .get("description")
                .and_then(Value::as_str)
                .is_some_and(|d| d.contains("60") && d.contains("wait_secs<=45"))
        );
        assert!(
            submit_wait_prop
                .get("type")
                .and_then(Value::as_array)
                .is_some_and(|types| types.contains(&json!("integer")))
        );
        let guard_prop = &exp_submit.input_schema["properties"]["guard"];
        let guard_desc = guard_prop
            .get("description")
            .and_then(Value::as_str)
            .ok_or("guard missing description")?;
        assert!(guard_desc.len() <= 35);
        let guard_props = guard_prop
            .get("properties")
            .and_then(Value::as_object)
            .ok_or("guard missing inline properties")?;
        for field_name in [
            "target_metric",
            "goal",
            "threshold",
            "patience_steps",
            "plateau_epsilon",
            "nan_patience",
        ] {
            let prop = guard_props
                .get(field_name)
                .ok_or_else(|| format!("guard missing property {field_name}"))?;
            let desc = prop
                .get("description")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("guard.{field_name} missing description"))?;
            assert!(
                desc.len() <= 35,
                "guard.{field_name} description exceeded 35 chars: {desc}"
            );
        }
        assert_eq!(guard_props["goal"]["enum"], json!(["min", "max"]));
        let submit_required = exp_submit
            .input_schema
            .get("required")
            .and_then(Value::as_array)
            .ok_or("exp_submit missing required array")?;
        assert!(submit_required.contains(&json!("name")));
        assert!(submit_required.contains(&json!("command")));
        assert!(!submit_required.contains(&json!("target")));
        assert!(!submit_required.contains(&json!("wait_secs")));
        assert!(!submit_required.contains(&json!("guard")));
        assert_eq!(submit_required.len(), 2);

        let gpu_live_prop = &workspace_status_tool.input_schema["properties"]["include_gpu_live"];
        let gpu_live_desc = gpu_live_prop
            .get("description")
            .and_then(Value::as_str)
            .ok_or("include_gpu_live missing description")?;
        assert!(gpu_live_desc.len() <= 30);
        assert!(
            gpu_live_prop
                .get("type")
                .and_then(Value::as_array)
                .is_some_and(|types| types.contains(&json!("boolean")))
        );
        let gpu_policy_prop = &exp_submit.input_schema["properties"]["gpu_policy"];
        let gpu_policy_desc = gpu_policy_prop
            .get("description")
            .and_then(Value::as_str)
            .ok_or("gpu_policy missing description")?;
        assert!(gpu_policy_desc.len() <= 30);
        let gpu_policy_props = gpu_policy_prop
            .get("properties")
            .and_then(Value::as_object)
            .ok_or("gpu_policy missing inline properties")?;
        assert_eq!(
            gpu_policy_props["mode"].get("enum"),
            Some(&json!(["auto", "none", "pin", "min_vram_mb"]))
        );

        let serialized = serde_json::to_string(&ListToolsResult::with_all_items(tools))?;
        assert_eq!(serialized.len(), 4946);
        assert!(
            serialized.len() <= MAX_TOOLS_LIST_BYTES,
            "tools/list serialized bytes {} exceeded limit {}",
            serialized.len(),
            MAX_TOOLS_LIST_BYTES
        );
        Ok(())
    }

    #[test]
    fn compact_tool_schema_strips_metadata_while_preserving_keywords_and_property_names()
    -> Result<(), Box<dyn Error>> {
        let mut raw: JsonObject = serde_json::from_value(json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "RootTitle",
            "type": "object",
            "$defs": {
                "Nested": {
                    "title": "NestedTitle",
                    "type": "string",
                    "enum": ["a", "b"]
                }
            },
            "properties": {
                "title": {
                    "title": "PropTitle",
                    "type": ["string", "null"],
                    "default": null,
                    "description": "User title field."
                },
                "ref_field": {
                    "$ref": "#/$defs/Nested"
                },
                "items_field": {
                    "type": "array",
                    "items": {
                        "title": "ItemTitle",
                        "type": "string"
                    }
                },
                "map_field": {
                    "type": "object",
                    "additionalProperties": {
                        "title": "ValTitle",
                        "type": "string"
                    }
                }
            },
            "required": ["ref_field"]
        }))?;

        compact_tool_schema(&mut raw);
        assert_no_schema_or_title_keys(&raw);
        assert_eq!(raw.get("type"), Some(&json!("object")));
        assert_eq!(raw.get("required"), Some(&json!(["ref_field"])));
        assert_eq!(raw["$defs"]["Nested"]["enum"], json!(["a", "b"]));
        assert_eq!(
            raw["properties"]["ref_field"]["$ref"],
            json!("#/$defs/Nested")
        );
        assert_eq!(
            raw["properties"]["title"]["description"],
            json!("User title field.")
        );
        assert!(raw["properties"]["title"].get("default").is_none());
        assert_eq!(
            raw["properties"]["items_field"]["items"]["type"],
            json!("string")
        );
        assert_eq!(
            raw["properties"]["map_field"]["additionalProperties"]["type"],
            json!("string")
        );
        Ok(())
    }

    #[test]
    fn args_deserialization_preserves_wire_contract() -> Result<(), Box<dyn Error>> {
        let ws: WorkspaceStatusArgs = serde_json::from_value(json!({}))?;
        assert_eq!(ws.recent_limit, None);
        assert_eq!(ws.include_runtime_env, None);
        assert_eq!(WorkspaceStatusInput::from(ws).include_runtime_env, None);

        let ws_false: WorkspaceStatusArgs =
            serde_json::from_value(json!({ "include_runtime_env": false }))?;
        assert_eq!(ws_false.include_runtime_env, Some(false));
        assert_eq!(
            WorkspaceStatusInput::from(ws_false).include_runtime_env,
            Some(false)
        );

        let ws_true: WorkspaceStatusArgs =
            serde_json::from_value(json!({ "include_runtime_env": true }))?;
        assert_eq!(ws_true.include_runtime_env, Some(true));
        assert_eq!(
            WorkspaceStatusInput::from(ws_true).include_runtime_env,
            Some(true)
        );

        let ws_tree: WorkspaceStatusArgs =
            serde_json::from_value(json!({ "include_artifacts_tree": true }))?;
        assert_eq!(ws_tree.include_artifacts_tree, Some(true));
        let ws_tree_input = WorkspaceStatusInput::from(ws_tree);
        assert_eq!(ws_tree_input.include_artifacts_tree, Some(true));
        assert_eq!(ws_tree_input.include_runtime_env, None);
        assert_eq!(ws_tree_input.include_repro_brief, None);

        let ws_brief: WorkspaceStatusArgs =
            serde_json::from_value(json!({ "include_repro_brief": true }))?;
        assert_eq!(ws_brief.include_repro_brief, Some(true));
        let ws_brief_input = WorkspaceStatusInput::from(ws_brief);
        assert_eq!(ws_brief_input.include_repro_brief, Some(true));
        assert_eq!(ws_brief_input.include_runtime_env, None);
        assert_eq!(ws_brief_input.include_artifacts_tree, None);

        let ws_gpu: WorkspaceStatusArgs =
            serde_json::from_value(json!({ "include_gpu_live": true }))?;
        assert_eq!(ws_gpu.include_gpu_live, Some(true));
        let ws_gpu_input = WorkspaceStatusInput::from(ws_gpu);
        assert_eq!(ws_gpu_input.include_gpu_live, Some(true));

        let submit_capture: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "capture",
            "command": ["python", "train.py"],
            "capture_artifacts": { "globs": ["*.pt", "**/*.json"], "max_entries": 32 }
        }))?;
        assert!(submit_capture.capture_artifacts.is_some());
        let capture_input = ExpSubmitInput::try_from(submit_capture)?;
        capture_input.validate()?;
        let spec = capture_input
            .capture_artifacts
            .as_ref()
            .ok_or("capture_artifacts missing after conversion")?;
        assert_eq!(spec.globs, vec!["*.pt".to_owned(), "**/*.json".to_owned()]);
        assert_eq!(spec.max_entries, Some(32));

        let submit_capture_default: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "capture_default",
            "command": ["python", "train.py"],
            "capture_artifacts": {}
        }))?;
        let default_capture_input = ExpSubmitInput::try_from(submit_capture_default)?;
        let default_spec = default_capture_input
            .capture_artifacts
            .as_ref()
            .ok_or("default capture_artifacts missing")?;
        assert!(default_spec.globs.is_empty());
        assert_eq!(default_spec.max_entries, None);

        let invalid_capture_input = ExpSubmitInput::try_from(ExpSubmitArgs {
            name: "bad_capture".to_owned(),
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: None,
            env: BTreeMap::new(),
            target: ExecTargetSpecArgs::Local,
            timeout_secs: None,
            run_audit: None,
            idempotency_key: None,
            wait_secs: None,
            capture_artifacts: Some(CaptureArtifactsArgs {
                globs: vec![String::new()],
                max_entries: None,
            }),
            guard: None,
            gpu_policy: None,
        })?;
        assert!(invalid_capture_input.validate().is_err());
        let invalid_capture_zero = ExpSubmitInput::try_from(ExpSubmitArgs {
            name: "bad_capture_zero".to_owned(),
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: None,
            env: BTreeMap::new(),
            target: ExecTargetSpecArgs::Local,
            timeout_secs: None,
            run_audit: None,
            idempotency_key: None,
            wait_secs: None,
            capture_artifacts: Some(CaptureArtifactsArgs {
                globs: Vec::new(),
                max_entries: Some(0),
            }),
            guard: None,
            gpu_policy: None,
        })?;
        assert!(invalid_capture_zero.validate().is_err());

        let submit_gpu_auto: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "gpu_auto",
            "command": ["python", "train.py"],
            "gpu_policy": { "mode": "auto" }
        }))?;
        assert_eq!(
            ExpSubmitInput::try_from(submit_gpu_auto)?.gpu_policy,
            Some(GpuPolicy::Auto)
        );
        let submit_gpu_pin: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "gpu_pin",
            "command": ["python", "train.py"],
            "gpu_policy": { "mode": "pin", "index": 1 }
        }))?;
        assert_eq!(
            ExpSubmitInput::try_from(submit_gpu_pin)?.gpu_policy,
            Some(GpuPolicy::Pin { index: 1 })
        );
        let submit_gpu_vram: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "gpu_vram",
            "command": ["python", "train.py"],
            "gpu_policy": { "mode": "min_vram_mb", "mb": 8192 }
        }))?;
        assert_eq!(
            ExpSubmitInput::try_from(submit_gpu_vram)?.gpu_policy,
            Some(GpuPolicy::MinVramMb { mb: 8192 })
        );
        let submit_gpu_bad_pin: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "gpu_bad_pin",
            "command": ["python", "train.py"],
            "gpu_policy": { "mode": "pin" }
        }))?;
        assert!(ExpSubmitInput::try_from(submit_gpu_bad_pin).is_err());
        let submit_gpu_bad_vram: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "gpu_bad_vram",
            "command": ["python", "train.py"],
            "gpu_policy": { "mode": "min_vram_mb", "mb": 0 }
        }))?;
        assert!(ExpSubmitInput::try_from(submit_gpu_bad_vram).is_err());

        let submit_default_target: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "t",
            "command": ["python", "train.py"]
        }))?;
        assert!(matches!(
            submit_default_target.target,
            ExecTargetSpecArgs::Local
        ));
        assert_eq!(submit_default_target.wait_secs, None);
        let default_input = ExpSubmitInput::try_from(submit_default_target)?;
        assert!(matches!(default_input.target, ExecTargetSpec::Local));
        assert_eq!(default_input.wait_secs, None);
        assert!(default_input.capture_artifacts.is_none());
        assert!(default_input.gpu_policy.is_none());

        let submit: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "train",
            "command": ["python", "train.py"],
            "target": { "kind": "ssh", "profile": "gpu0" }
        }))?;
        assert!(matches!(
            submit.target,
            ExecTargetSpecArgs::Ssh { ref profile } if profile == "gpu0"
        ));
        assert_eq!(submit.wait_secs, None);
        let ssh_input = ExpSubmitInput::try_from(submit)?;
        assert!(matches!(
            ssh_input.target,
            ExecTargetSpec::Ssh { ref profile } if profile == "gpu0"
        ));
        assert_eq!(ssh_input.wait_secs, None);

        let submit_with_wait: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "train_wait",
            "command": ["python", "train.py"],
            "target": { "kind": "local" },
            "wait_secs": 15
        }))?;
        assert!(matches!(submit_with_wait.target, ExecTargetSpecArgs::Local));
        assert_eq!(submit_with_wait.wait_secs, Some(15));
        let local_input = ExpSubmitInput::try_from(submit_with_wait)?;
        assert!(matches!(local_input.target, ExecTargetSpec::Local));
        assert_eq!(local_input.wait_secs, Some(15));
        assert!(local_input.guard.is_none());

        let submit_with_guard: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "train_guard",
            "command": ["python", "train.py"],
            "guard": {
                "target_metric": "total_loss",
                "goal": "min",
                "threshold": 0.25
            }
        }))?;
        let guard_input = ExpSubmitInput::try_from(submit_with_guard)?;
        guard_input.validate()?;
        let guard = guard_input.guard.ok_or("missing converted guard")?;
        assert_eq!(guard.target_metric, "total_loss");
        assert_eq!(guard.goal, GuardGoal::Min);
        assert!((guard.threshold - 0.25).abs() < f64::EPSILON);
        assert_eq!(guard.patience_steps, DEFAULT_GUARD_PATIENCE_STEPS);
        assert!((guard.plateau_epsilon - DEFAULT_GUARD_PLATEAU_EPSILON).abs() < f64::EPSILON);
        assert_eq!(guard.nan_patience, DEFAULT_GUARD_NAN_PATIENCE);

        let submit_custom_guard: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "train_guard_max",
            "command": ["python", "train.py"],
            "guard": {
                "target_metric": "val_acc",
                "goal": "max",
                "threshold": 0.92,
                "patience_steps": 6,
                "plateau_epsilon": 0.001,
                "nan_patience": 3
            }
        }))?;
        let custom_input = ExpSubmitInput::try_from(submit_custom_guard)?;
        custom_input.validate()?;
        let custom_guard = custom_input.guard.ok_or("missing custom guard")?;
        assert_eq!(custom_guard.goal, GuardGoal::Max);
        assert_eq!(custom_guard.patience_steps, 6);
        assert_eq!(custom_guard.nan_patience, 3);

        let invalid_goal = serde_json::from_value::<ExpSubmitArgs>(json!({
            "name": "bad_goal",
            "command": ["python", "train.py"],
            "guard": {
                "target_metric": "loss",
                "goal": "avg",
                "threshold": 0.1
            }
        }));
        assert!(invalid_goal.is_err());

        let invalid_guard_args: ExpSubmitArgs = serde_json::from_value(json!({
            "name": "bad_guard",
            "command": ["python", "train.py"],
            "guard": {
                "target_metric": "   ",
                "goal": "min",
                "threshold": 0.1
            }
        }))?;
        assert!(
            ExpSubmitInput::try_from(invalid_guard_args)?
                .validate()
                .is_err()
        );

        let control_queue: ExpControlArgs = serde_json::from_value(json!({
            "action": "queue"
        }))?;
        assert!(matches!(control_queue.action, ControlActionArgs::Queue));
        assert_eq!(control_queue.exp_id, None);
        assert_eq!(
            ExpControlInput::try_from(control_queue)?.action,
            ControlAction::Queue
        );

        let control: ExpControlArgs = serde_json::from_value(json!({
            "action": "recover_orphans"
        }))?;
        assert!(matches!(control.action, ControlActionArgs::RecoverOrphans));
        assert_eq!(control.exp_id, None);
        assert_eq!(control.wait_secs, None);
        assert_eq!(ExpControlInput::try_from(control)?.wait_secs, None);

        let control_with_wait: ExpControlArgs = serde_json::from_value(json!({
            "action": "status",
            "exp_id": "exp_01",
            "wait_secs": 30
        }))?;
        assert_eq!(control_with_wait.wait_secs, Some(30));
        assert_eq!(
            ExpControlInput::try_from(control_with_wait)?.wait_secs,
            Some(30)
        );

        let log_default: LogAndMetricsArgs = serde_json::from_value(json!({
            "exp_id": "exp_01",
            "mode": "summary"
        }))?;
        assert!(matches!(log_default.mode, LogQueryModeArgs::Summary));
        assert!(log_default.stream.is_none());

        let log_stderr: LogAndMetricsArgs = serde_json::from_value(json!({
            "exp_id": "exp_01",
            "mode": "tail",
            "stream": "stderr"
        }))?;
        assert!(matches!(log_stderr.stream, Some(LogStreamArgs::Stderr)));

        let log_artifacts: LogAndMetricsArgs = serde_json::from_value(json!({
            "exp_id": "exp_01",
            "mode": "artifacts",
            "query": "converged"
        }))?;
        assert!(matches!(log_artifacts.mode, LogQueryModeArgs::Artifacts));
        assert_eq!(
            LogQueryMode::from(log_artifacts.mode),
            LogQueryMode::Artifacts
        );
        assert_eq!(
            serde_json::to_string(&LogQueryMode::Artifacts)?,
            "\"artifacts\""
        );

        let log_compare: LogAndMetricsArgs = serde_json::from_value(json!({
            "exp_id": "exp_01",
            "mode": "compare",
            "compare_exp_ids": ["exp_02", "exp_03"],
            "external_runs": ["runs/wandb_01"]
        }))?;
        assert!(matches!(log_compare.mode, LogQueryModeArgs::Compare));
        let compare_input = LogAndMetricsInput::try_from(log_compare)?;
        compare_input.validate()?;
        assert_eq!(compare_input.mode, LogQueryMode::Compare);
        assert_eq!(
            compare_input.compare_exp_ids,
            Some(vec![
                ExperimentId::new("exp_02")?,
                ExperimentId::new("exp_03")?
            ])
        );
        assert_eq!(
            compare_input.external_runs,
            Some(vec!["runs/wandb_01".to_owned()])
        );
        assert_eq!(
            serde_json::to_string(&LogQueryMode::Compare)?,
            "\"compare\""
        );

        let bad_compare_peer: LogAndMetricsArgs = serde_json::from_value(json!({
            "exp_id": "exp_01",
            "mode": "compare",
            "compare_exp_ids": ["../escape"]
        }))?;
        assert_eq!(
            LogAndMetricsInput::try_from(bad_compare_peer)
                .err()
                .map(|e| e.code()),
            Some(siftrun_core::ErrorCode::PathTraversalDenied)
        );
        Ok(())
    }

    #[test]
    fn server_instructions_budget_and_guidance_contract() {
        let instructions = crate::server::SERVER_INSTRUCTIONS;
        assert!(!instructions.is_empty());
        assert!(
            instructions.len() <= crate::server::MAX_SERVER_INSTRUCTIONS_BYTES,
            "SERVER_INSTRUCTIONS bytes {} exceeded {}",
            instructions.len(),
            crate::server::MAX_SERVER_INSTRUCTIONS_BYTES
        );
        assert!(instructions.contains("wait_secs<=45"));
        assert!(instructions.contains("include_runtime_env"));
        assert!(instructions.contains("include_repro_brief"));
        assert!(instructions.contains("audit"));
    }

    #[test]
    fn invalid_experiment_id_maps_to_path_traversal_denied() {
        let args = ExpControlArgs {
            action: ControlActionArgs::Status,
            exp_id: Some("../secret".to_owned()),
            reason: None,
            wait_secs: None,
        };
        let err = ExpControlInput::try_from(args).err();
        assert_eq!(
            err.map(|e| e.code()),
            Some(siftrun_core::ErrorCode::PathTraversalDenied)
        );
    }
}
