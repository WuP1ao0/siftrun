use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rmcp::handler::server::common::reject_cursor;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
    JsonObject, ListToolsResult, NumberOrString, PaginatedRequestParams, ProtocolVersion,
    ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::RequestContext;
use rmcp::{ErrorData, RoleServer, ServerHandler};
use serde::de::DeserializeOwned;
use siftrun_core::{
    BoundedJson, CoreError, EnvelopeShrinkable, EnvelopeStatus, ExpControlInput, ExpSubmitInput,
    LogAndMetricsInput, MAX_ID_LEN, RequestId, ResponseEnvelope, WorkspaceStatusInput,
    validate_wait_secs,
};
use siftrun_worker::WorkerRuntime;

use crate::schema::{
    ExpControlArgs, ExpSubmitArgs, LogAndMetricsArgs, TOOL_EXP_CONTROL, TOOL_EXP_SUBMIT,
    TOOL_LOG_AND_METRICS, TOOL_WORKSPACE_STATUS, WorkspaceStatusArgs, build_tool_catalog,
};
use crate::{CRATE_NAME, CRATE_VERSION, McpAppError};

pub const MAX_SERVER_INSTRUCTIONS_BYTES: usize = 240;

pub(crate) const SERVER_INSTRUCTIONS: &str = "siftrun: runs, summary, metrics (<=4096B). wait_secs<=45 on exp_submit/exp_control (avoid polling); workspace_status(include_runtime_env=true,include_repro_brief=true) checks env/compaction brief once; unchanged audits omitted.";

#[derive(Clone)]
pub struct SiftrunMcpServer {
    runtime: Arc<WorkerRuntime>,
    tools: Vec<Tool>,
    request_seq: Arc<AtomicU64>,
}

impl SiftrunMcpServer {
    pub fn new(runtime: Arc<WorkerRuntime>) -> Result<Self, McpAppError> {
        let tools = build_tool_catalog()?;
        Ok(Self {
            runtime,
            tools,
            request_seq: Arc::new(AtomicU64::new(1)),
        })
    }

    pub fn runtime(&self) -> &Arc<WorkerRuntime> {
        &self.runtime
    }

    fn allocate_request_id(&self, rpc_id: &rmcp::model::RequestId) -> RequestId {
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        sanitize_rpc_request_id(rpc_id, seq)
    }

    async fn dispatch_tool(
        &self,
        tool_name: &str,
        arguments: Option<JsonObject>,
        request_id: RequestId,
    ) -> Result<CallToolResponse, ErrorData> {
        match tool_name {
            TOOL_WORKSPACE_STATUS => {
                let args: WorkspaceStatusArgs = match decode_tool_args(arguments) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        return Ok(bounded_error_response(
                            TOOL_WORKSPACE_STATUS,
                            request_id,
                            err,
                        ));
                    }
                };
                let input: WorkspaceStatusInput = args.into();
                let envelope = self.runtime.workspace_status(request_id, input).await;
                Ok(envelope_to_call_response(envelope))
            }
            TOOL_EXP_SUBMIT => {
                let args: ExpSubmitArgs = match decode_tool_args(arguments) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        return Ok(bounded_error_response(TOOL_EXP_SUBMIT, request_id, err));
                    }
                };
                let input = match ExpSubmitInput::try_from(args) {
                    Ok(converted) => converted,
                    Err(err) => {
                        return Ok(bounded_error_response(TOOL_EXP_SUBMIT, request_id, err));
                    }
                };
                if let Err(err) = validate_wait_secs(input.wait_secs) {
                    return Ok(bounded_error_response(TOOL_EXP_SUBMIT, request_id, err));
                }
                if let Err(err) = input.validate() {
                    return Ok(bounded_error_response(TOOL_EXP_SUBMIT, request_id, err));
                }
                let envelope = self.runtime.submit_experiment(request_id, input).await;
                Ok(envelope_to_call_response(envelope))
            }
            TOOL_EXP_CONTROL => {
                let args: ExpControlArgs = match decode_tool_args(arguments) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        return Ok(bounded_error_response(TOOL_EXP_CONTROL, request_id, err));
                    }
                };
                let input = match ExpControlInput::try_from(args) {
                    Ok(converted) => converted,
                    Err(err) => {
                        return Ok(bounded_error_response(TOOL_EXP_CONTROL, request_id, err));
                    }
                };
                if let Err(err) = validate_wait_secs(input.wait_secs) {
                    return Ok(bounded_error_response(TOOL_EXP_CONTROL, request_id, err));
                }
                let envelope = self.runtime.control_experiment(request_id, input).await;
                Ok(envelope_to_call_response(envelope))
            }
            TOOL_LOG_AND_METRICS => {
                let args: LogAndMetricsArgs = match decode_tool_args(arguments) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        return Ok(bounded_error_response(
                            TOOL_LOG_AND_METRICS,
                            request_id,
                            err,
                        ));
                    }
                };
                let input = match LogAndMetricsInput::try_from(args) {
                    Ok(converted) => converted,
                    Err(err) => {
                        return Ok(bounded_error_response(
                            TOOL_LOG_AND_METRICS,
                            request_id,
                            err,
                        ));
                    }
                };
                if let Err(err) = input.validate() {
                    return Ok(bounded_error_response(
                        TOOL_LOG_AND_METRICS,
                        request_id,
                        err,
                    ));
                }
                let runtime = Arc::clone(&self.runtime);
                let req_id_for_task = request_id.clone();
                let outcome = tokio::task::spawn_blocking(move || {
                    runtime.query_log_and_metrics(req_id_for_task, input)
                })
                .await;
                match outcome {
                    Ok(envelope) => Ok(envelope_to_call_response(envelope)),
                    Err(join_err) => Ok(bounded_error_response(
                        TOOL_LOG_AND_METRICS,
                        request_id,
                        CoreError::InternalError(format!("blocking task failed: {join_err}")),
                    )),
                }
            }
            unknown => Err(ErrorData::invalid_params(
                format!("tool not found: {unknown}"),
                None,
            )),
        }
    }
}

impl ServerHandler for SiftrunMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_protocol_version(ProtocolVersion::LATEST_WITH_INITIALIZE)
            .with_server_info(Implementation::new(CRATE_NAME, CRATE_VERSION))
            .with_instructions(SERVER_INSTRUCTIONS)
    }

    fn list_tools(
        &self,
        request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ListToolsResult, ErrorData>> + Send + '_ {
        let result = reject_cursor(request.as_ref())
            .map(|()| ListToolsResult::with_all_items(self.tools.clone()));
        std::future::ready(result)
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        self.tools
            .iter()
            .find(|tool| tool.name.as_ref() == name)
            .cloned()
    }

    fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<CallToolResponse, ErrorData>> + Send + '_ {
        let request_id = self.allocate_request_id(&context.id);
        let tool_name = request.name;
        let arguments = request.arguments;
        async move {
            self.dispatch_tool(tool_name.as_ref(), arguments, request_id)
                .await
        }
    }
}

fn decode_tool_args<T: DeserializeOwned>(arguments: Option<JsonObject>) -> Result<T, CoreError> {
    let map = arguments.unwrap_or_default();
    serde_json::from_value(serde_json::Value::Object(map))
        .map_err(|err| CoreError::InvalidInput(format!("invalid tool arguments: {err}")))
}

fn envelope_to_call_response<T>(envelope: ResponseEnvelope<T>) -> CallToolResponse
where
    T: serde::Serialize + EnvelopeShrinkable,
{
    let initial_error = envelope.status == EnvelopeStatus::Error;
    let bounded = envelope.into_bounded_json();
    bounded_to_call_response(bounded, initial_error)
}

fn bounded_error_response(tool: &str, request_id: RequestId, err: CoreError) -> CallToolResponse {
    let bounded =
        ResponseEnvelope::<()>::err(tool, request_id, err.to_structured()).into_bounded_json();
    bounded_to_call_response(bounded, true)
}

fn bounded_to_call_response(bounded: BoundedJson, initial_error: bool) -> CallToolResponse {
    let is_error = initial_error || bounded.as_str().contains(r#""status":"error""#);
    let content = vec![ContentBlock::text(bounded.into_inner())];
    let result = if is_error {
        CallToolResult::error(content)
    } else {
        CallToolResult::success(content)
    };
    CallToolResponse::from(result)
}

pub fn sanitize_rpc_request_id(rpc_id: &rmcp::model::RequestId, fallback_seq: u64) -> RequestId {
    let raw = match rpc_id {
        NumberOrString::Number(n) => format!("rpc_{n}"),
        NumberOrString::String(s) => {
            let mut sanitized = String::with_capacity(s.len().min(MAX_ID_LEN));
            for ch in s.chars() {
                if sanitized.len() >= MAX_ID_LEN {
                    break;
                }
                if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                    sanitized.push(ch);
                } else {
                    sanitized.push('_');
                }
            }
            if sanitized.is_empty() {
                format!("rpc_req_{fallback_seq}")
            } else {
                sanitized
            }
        }
    };

    if let Ok(valid) = RequestId::new(raw) {
        return valid;
    }
    match RequestId::new(format!("rpc_req_{fallback_seq}")) {
        Ok(valid) => valid,
        Err(_) => match RequestId::new("rpc_req_fallback") {
            Ok(valid) => valid,
            Err(_) => unreachable_fallback_id(),
        },
    }
}

fn unreachable_fallback_id() -> RequestId {
    match RequestId::try_from("req") {
        Ok(valid) => valid,
        Err(_) => match serde_json::from_str::<RequestId>("\"req\"") {
            Ok(valid) => valid,
            Err(_) => loop {
                std::hint::spin_loop();
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    #[test]
    fn server_instructions_are_concise_and_summary_first() {
        assert!(!SERVER_INSTRUCTIONS.is_empty());
        assert!(
            SERVER_INSTRUCTIONS.len() <= MAX_SERVER_INSTRUCTIONS_BYTES,
            "SERVER_INSTRUCTIONS bytes {} exceeded {}",
            SERVER_INSTRUCTIONS.len(),
            MAX_SERVER_INSTRUCTIONS_BYTES
        );
        assert!(SERVER_INSTRUCTIONS.contains("summary"));
        assert!(SERVER_INSTRUCTIONS.contains("4096"));
        assert!(SERVER_INSTRUCTIONS.contains("wait_secs<=45"));
        assert!(SERVER_INSTRUCTIONS.contains("include_runtime_env"));
        assert!(SERVER_INSTRUCTIONS.contains("include_repro_brief"));
        assert!(SERVER_INSTRUCTIONS.contains("exp_submit"));
        assert!(SERVER_INSTRUCTIONS.contains("exp_control"));
        assert!(SERVER_INSTRUCTIONS.contains("polling"));
    }

    #[test]
    fn sanitizes_arbitrary_rpc_request_ids() -> Result<(), Box<dyn Error>> {
        let num_id = sanitize_rpc_request_id(&NumberOrString::Number(42), 1);
        assert_eq!(num_id.as_str(), "rpc_42");

        let traversal_id =
            sanitize_rpc_request_id(&NumberOrString::String(Arc::from("../bad/id?x=1")), 2);
        assert!(!traversal_id.as_str().contains(".."));
        assert!(!traversal_id.as_str().contains('/'));

        let long_str = "a".repeat(256);
        let long_id = sanitize_rpc_request_id(&NumberOrString::String(Arc::from(long_str)), 3);
        assert_eq!(long_id.as_str().len(), MAX_ID_LEN);
        Ok(())
    }
}
