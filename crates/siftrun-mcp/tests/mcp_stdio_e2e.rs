use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use siftrun_core::{
    ArtifactRef, CONFIG_SCHEMA_VERSION, ENVELOPE_VERSION, ExecTargetSpec, ExperimentId,
    ExperimentStatus, ExperimentStore, LogStream, MAX_ENVELOPE_BYTES, NewExperiment, NewLogChunk,
    SQLITE_SCHEMA_VERSION, StatusTransition, WorkspaceId, WorkspaceRecord,
};
use siftrun_mcp::schema::MAX_TOOLS_LIST_BYTES;
use siftrun_mcp::server::MAX_SERVER_INSTRUCTIONS_BYTES;
use siftrun_store::SqliteExperimentStore;

const RPC_TIMEOUT: Duration = Duration::from_secs(15);
static RUNTIME_ENV_PROBE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "siftrun_mcp_e2e_{label}_{}_{nanos}",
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

struct McpStdioClient {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout_rx: Receiver<Result<String, String>>,
    stdout_thread: Option<JoinHandle<()>>,
    stderr_thread: Option<JoinHandle<String>>,
    next_id: i64,
    raw_stdout_lines: Vec<String>,
    max_envelope_bytes: usize,
}

impl McpStdioClient {
    fn spawn(
        workspace: &Path,
        extra_args: &[&str],
        use_env_workspace: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let bin = env!("CARGO_BIN_EXE_siftrun-mcp");
        let mut cmd = Command::new(bin);
        if use_env_workspace {
            cmd.env("SIFTRUN_WORKSPACE", workspace);
        } else {
            cmd.arg("--workspace").arg(workspace);
        }
        for arg in extra_args {
            cmd.arg(arg);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take().ok_or("failed to capture child stdin")?;
        let stdout = child
            .stdout
            .take()
            .ok_or("failed to capture child stdout")?;
        let stderr = child
            .stderr
            .take()
            .ok_or("failed to capture child stderr")?;

        let (tx, rx) = mpsc::channel();
        let stdout_thread = std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(text) => {
                        if tx.send(Ok(text)).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(Err(err.to_string()));
                        break;
                    }
                }
            }
        });

        let stderr_thread = std::thread::spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut collected = String::new();
            let _ = std::io::Read::read_to_string(&mut reader, &mut collected);
            collected
        });

        Ok(Self {
            child,
            stdin: Some(stdin),
            stdout_rx: rx,
            stdout_thread: Some(stdout_thread),
            stderr_thread: Some(stderr_thread),
            next_id: 1,
            raw_stdout_lines: Vec::new(),
            max_envelope_bytes: 0,
        })
    }

    fn send_json(&mut self, msg: &Value) -> Result<(), Box<dyn Error>> {
        let stdin = self.stdin.as_mut().ok_or("stdin already closed")?;
        let line = serde_json::to_string(msg)?;
        stdin.write_all(line.as_bytes())?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        Ok(())
    }

    fn request(&mut self, method: &str, params: Value) -> Result<Value, Box<dyn Error>> {
        let id = self.next_id;
        self.next_id += 1;
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        self.send_json(&payload)?;
        let resp = self.recv_json()?;
        assert_eq!(resp.get("jsonrpc"), Some(&json!("2.0")));
        assert_eq!(resp.get("id"), Some(&json!(id)));
        Ok(resp)
    }

    fn notify(&mut self, method: &str, params: Value) -> Result<(), Box<dyn Error>> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        self.send_json(&payload)
    }

    fn recv_json(&mut self) -> Result<Value, Box<dyn Error>> {
        let line = self
            .stdout_rx
            .recv_timeout(RPC_TIMEOUT)
            .map_err(|err| format!("timed out waiting for MCP stdout response: {err}"))?
            .map_err(|err| format!("stdout read error: {err}"))?;
        let parsed: Value = serde_json::from_str(&line)
            .map_err(|err| format!("stdout line is not valid JSON-RPC: {err}; raw={line:?}"))?;
        assert_eq!(parsed.get("jsonrpc"), Some(&json!("2.0")));
        self.raw_stdout_lines.push(line);
        Ok(parsed)
    }

    fn initialize(&mut self) -> Result<Value, Box<dyn Error>> {
        let resp = self.request(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {
                    "name": "siftrun-e2e-test",
                    "version": "0.1.0"
                }
            }),
        )?;
        self.notify("notifications/initialized", json!({}))?;
        Ok(resp)
    }

    fn call_tool(&mut self, name: &str, arguments: Value) -> Result<(Value, bool), Box<dyn Error>> {
        let resp = self.request(
            "tools/call",
            json!({
                "name": name,
                "arguments": arguments
            }),
        )?;
        let result = resp
            .get("result")
            .ok_or_else(|| format!("expected result in tools/call response: {resp}"))?;
        let is_error = result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let text = result
            .get("content")
            .and_then(Value::as_array)
            .and_then(|items| items.first())
            .and_then(|item| item.get("text"))
            .and_then(Value::as_str)
            .ok_or_else(|| format!("expected text content in tools/call result: {result}"))?;

        assert!(
            text.len() <= MAX_ENVELOPE_BYTES,
            "envelope exceeded {MAX_ENVELOPE_BYTES} bytes: {}",
            text.len()
        );
        self.max_envelope_bytes = self.max_envelope_bytes.max(text.len());

        let envelope: Value = serde_json::from_str(text)?;
        assert_eq!(
            envelope.get("envelope_version"),
            Some(&json!(ENVELOPE_VERSION))
        );
        assert_eq!(envelope.get("tool"), Some(&json!(name)));
        Ok((envelope, is_error))
    }

    fn finish(
        mut self,
    ) -> Result<(std::process::ExitStatus, String, usize, usize), Box<dyn Error>> {
        self.stdin.take();
        while let Ok(item) = self.stdout_rx.recv_timeout(Duration::from_secs(5)) {
            let line = item.map_err(|err| format!("stdout read error on drain: {err}"))?;
            let parsed: Value = serde_json::from_str(&line)
                .map_err(|err| format!("stray non-JSON stdout line: {err}; raw={line:?}"))?;
            assert_eq!(parsed.get("jsonrpc"), Some(&json!("2.0")));
            self.raw_stdout_lines.push(line);
        }
        let status = self.child.wait()?;
        if let Some(handle) = self.stdout_thread.take() {
            let _ = handle.join();
        }
        let stderr = match self.stderr_thread.take() {
            Some(handle) => handle.join().unwrap_or_default(),
            None => String::new(),
        };
        Ok((
            status,
            stderr,
            self.raw_stdout_lines.len(),
            self.max_envelope_bytes,
        ))
    }
}

impl Drop for McpStdioClient {
    fn drop(&mut self) {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn find_python_binary() -> Option<String> {
    let candidates = if cfg!(windows) {
        ["python", "python3"]
    } else {
        ["python3", "python"]
    };
    for candidate in candidates {
        let ok = Command::new(candidate)
            .arg("--version")
            .output()
            .map(|out| out.status.success())
            .unwrap_or(false);
        if ok {
            return Some(candidate.to_owned());
        }
    }
    None
}

fn build_noisy_metrics_command() -> Vec<String> {
    if let Some(python) = find_python_binary() {
        let script = concat!(
            "import sys;",
            "sys.stdout.write('\\x1b[33mEpoch 1/1: 50%|###| 50/100\\x1b[0m\\r\\x1b[32mEpoch 1/1: 100%|######| 100/100\\x1b[0m\\n');",
            "sys.stdout.write('step=100 epoch=1 loss=0.412 acc=89.5%\\n');",
            "sys.stdout.write('CUDA_MARKER_SEARCH_HIT training_done\\n');",
            "sys.stdout.flush()"
        );
        return vec![python, "-c".to_owned(), script.to_owned()];
    }

    #[cfg(unix)]
    {
        vec![
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            "printf 'step=100 epoch=1 loss=0.412 acc=89.5%%\\nCUDA_MARKER_SEARCH_HIT training_done\\n'".to_owned(),
        ]
    }

    #[cfg(windows)]
    {
        vec![
            "powershell.exe".to_owned(),
            "-NoProfile".to_owned(),
            "-NonInteractive".to_owned(),
            "-Command".to_owned(),
            "[Console]::Out.WriteLine('step=100 epoch=1 loss=0.412 acc=89.5%'); [Console]::Out.WriteLine('CUDA_MARKER_SEARCH_HIT training_done')".to_owned(),
        ]
    }
}

fn build_long_running_command() -> Vec<String> {
    #[cfg(unix)]
    {
        vec!["sleep".to_owned(), "30".to_owned()]
    }

    #[cfg(windows)]
    {
        vec![
            "ping".to_owned(),
            "-n".to_owned(),
            "30".to_owned(),
            "127.0.0.1".to_owned(),
        ]
    }
}

fn wait_for_terminal_status(
    client: &mut McpStdioClient,
    exp_id: &str,
    timeout: Duration,
) -> Result<Value, Box<dyn Error>> {
    let deadline = Instant::now() + timeout;
    loop {
        let (env, is_err) = client.call_tool(
            "exp_control",
            json!({
                "action": "status",
                "exp_id": exp_id
            }),
        )?;
        assert!(!is_err, "exp_control(status) failed: {env}");
        let status = env["data"]["current_status"]
            .as_str()
            .ok_or("missing current_status")?;
        if matches!(
            status,
            "succeeded" | "failed" | "cancelled" | "orphaned" | "timed_out"
        ) {
            return Ok(env);
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting for experiment {exp_id} to finish; last status={status}"
            )
            .into());
        }
        std::thread::sleep(Duration::from_millis(40));
    }
}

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
fn mcp_stdio_full_lifecycle_handshake_tools_and_stdout_purity() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("full_lifecycle")?;
    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;

    let init_resp = client.initialize()?;
    let init_result = init_resp.get("result").ok_or("missing initialize result")?;
    assert_eq!(init_result["protocolVersion"], json!("2025-11-25"));
    assert_eq!(init_result["serverInfo"]["name"], json!("siftrun-mcp"));
    assert!(init_result["capabilities"]["tools"].is_object());
    let instructions = init_result["instructions"]
        .as_str()
        .ok_or("missing initialize.result.instructions")?;
    assert!(!instructions.is_empty());
    assert!(
        instructions.len() <= MAX_SERVER_INSTRUCTIONS_BYTES,
        "instructions length {} exceeded {}B",
        instructions.len(),
        MAX_SERVER_INSTRUCTIONS_BYTES
    );
    assert!(instructions.contains("summary"));
    assert!(instructions.contains("wait_secs"));

    let list_resp = client.request("tools/list", json!({}))?;
    let list_result = list_resp.get("result").ok_or("missing tools/list result")?;
    let list_result_json = serde_json::to_string(list_result)?;
    assert_eq!(
        list_result_json.len(),
        4922,
        "live tools/list result drifted from 4922 bytes: {}",
        list_result_json.len()
    );
    assert!(
        list_result_json.len() <= MAX_TOOLS_LIST_BYTES,
        "tools/list serialized bytes {} exceeded {}B",
        list_result_json.len(),
        MAX_TOOLS_LIST_BYTES
    );
    let tools = list_result["tools"]
        .as_array()
        .ok_or("tools/list result.tools is not an array")?;
    assert_eq!(tools.len(), 4);
    let tool_names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect();
    assert_eq!(
        tool_names,
        vec![
            "workspace_status",
            "exp_submit",
            "exp_control",
            "log_and_metrics",
        ]
    );
    for tool in tools {
        let input_schema = tool["inputSchema"]
            .as_object()
            .ok_or("tool inputSchema is not an object")?;
        assert_eq!(input_schema.get("type"), Some(&json!("object")));
        assert!(input_schema.get("properties").is_some_and(Value::is_object));
        assert!(tool["annotations"].is_object());
        assert_no_schema_or_title_keys(input_schema);
    }

    let exp_submit_tool = tools
        .iter()
        .find(|t| t["name"] == json!("exp_submit"))
        .ok_or("missing exp_submit in tools/list")?;
    let submit_wait_prop = &exp_submit_tool["inputSchema"]["properties"]["wait_secs"];
    assert_eq!(submit_wait_prop["minimum"], json!(0));
    assert!(
        submit_wait_prop["type"]
            .as_array()
            .is_some_and(|types| types.contains(&json!("integer")))
    );
    assert!(
        submit_wait_prop["description"]
            .as_str()
            .is_some_and(|desc| desc.contains("60"))
    );
    assert!(
        exp_submit_tool["inputSchema"]
            .get("required")
            .and_then(Value::as_array)
            .is_none_or(|req| !req.contains(&json!("wait_secs")))
    );

    let exp_control_tool = tools
        .iter()
        .find(|t| t["name"] == json!("exp_control"))
        .ok_or("missing exp_control in tools/list")?;
    let action_prop = &exp_control_tool["inputSchema"]["properties"]["action"];
    assert_eq!(
        action_prop["enum"],
        json!(["status", "cancel", "retry", "recover_orphans", "queue"])
    );
    assert!(action_prop.get("oneOf").is_none());
    let control_wait_prop = &exp_control_tool["inputSchema"]["properties"]["wait_secs"];
    assert_eq!(control_wait_prop["minimum"], json!(0));
    assert!(
        control_wait_prop["type"]
            .as_array()
            .is_some_and(|types| types.contains(&json!("integer")))
    );
    assert!(
        control_wait_prop["description"]
            .as_str()
            .is_some_and(|desc| desc.contains("60"))
    );
    assert!(
        exp_control_tool["inputSchema"]
            .get("required")
            .and_then(Value::as_array)
            .is_none_or(|req| !req.contains(&json!("wait_secs")))
    );

    let log_tool = tools
        .iter()
        .find(|t| t["name"] == json!("log_and_metrics"))
        .ok_or("missing log_and_metrics in tools/list")?;
    let mode_prop = &log_tool["inputSchema"]["properties"]["mode"];
    assert_eq!(
        mode_prop["enum"],
        json!([
            "summary",
            "search",
            "tail",
            "metrics",
            "artifacts",
            "compare"
        ])
    );
    assert!(mode_prop.get("oneOf").is_none());

    let stream_prop = &log_tool["inputSchema"]["properties"]["stream"];
    let stream_enum = stream_prop["enum"]
        .as_array()
        .ok_or("log_and_metrics stream missing flat enum array")?;
    assert!(stream_enum.contains(&json!("stdout")));
    assert!(stream_enum.contains(&json!("stderr")));
    assert!(stream_prop.get("oneOf").is_none());

    let (ws_env, ws_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!ws_err);
    assert_eq!(ws_env["status"], json!("ok"));
    assert_eq!(
        ws_env["data"]["sqlite_schema_version"],
        json!(SQLITE_SCHEMA_VERSION)
    );
    assert_eq!(
        ws_env["data"]["config_version"],
        json!(CONFIG_SCHEMA_VERSION)
    );
    assert_eq!(ws_env["data"]["auditor"]["auditor_id"], json!("noop"));

    let submit_cmd = build_noisy_metrics_command();
    let (submit_env, submit_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "e2e_train_run",
            "command": submit_cmd,
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": true,
            "idempotency_key": "e2e_idem_001"
        }),
    )?;
    assert!(!submit_err);
    assert_eq!(submit_env["status"], json!("degraded"));
    assert_eq!(submit_env["data"]["deduplicated"], json!(false));
    assert_eq!(
        submit_env["data"]["audit_summary"]["verdict"],
        json!("unavailable")
    );
    let exp_id = submit_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp_id")?
        .to_owned();

    let (dup_env, dup_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "e2e_train_run",
            "command": build_noisy_metrics_command(),
            "target": { "kind": "local" },
            "idempotency_key": "e2e_idem_001"
        }),
    )?;
    assert!(!dup_err);
    assert_eq!(dup_env["data"]["exp_id"], json!(exp_id));
    assert_eq!(dup_env["data"]["deduplicated"], json!(true));

    let final_status = wait_for_terminal_status(&mut client, &exp_id, Duration::from_secs(15))?;
    assert_eq!(final_status["data"]["current_status"], json!("succeeded"));
    assert_eq!(final_status["data"]["exit_code"], json!(0));

    let (summary_env, summary_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp_id,
            "mode": "summary",
            "limit": 20
        }),
    )?;
    assert!(!summary_err);
    assert_eq!(summary_env["status"], json!("ok"));
    assert!(
        summary_env["data"]["compression"]["raw_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );
    assert!(summary_env["data"]["artifact_ref"].is_string());

    let (search_env, search_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp_id,
            "mode": "search",
            "query": "CUDA_MARKER_SEARCH_HIT"
        }),
    )?;
    assert!(!search_err);
    let search_lines = search_env["data"]["log_lines"]
        .as_array()
        .ok_or("missing search log_lines")?;
    assert!(
        search_lines.iter().any(|line| {
            line["text"]
                .as_str()
                .is_some_and(|t| t.contains("CUDA_MARKER_SEARCH_HIT"))
        }),
        "expected FTS5 search hit in {search_env}"
    );

    let (tail_env, tail_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp_id,
            "mode": "tail",
            "limit": 5
        }),
    )?;
    assert!(!tail_err);
    assert!(
        !tail_env["data"]["log_lines"]
            .as_array()
            .ok_or("missing tail log_lines")?
            .is_empty()
    );

    let (metrics_env, metrics_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp_id,
            "mode": "metrics",
            "metric_names": ["loss", "acc"]
        }),
    )?;
    assert!(!metrics_err);
    let metrics = metrics_env["data"]["metrics"]
        .as_array()
        .ok_or("missing metrics array")?;
    let loss_val = metrics
        .iter()
        .find(|m| m["name"] == json!("loss"))
        .and_then(|m| m["value_f64"].as_f64())
        .ok_or("missing loss metric")?;
    assert!((loss_val - 0.412).abs() <= 1e-6);
    let acc_val = metrics
        .iter()
        .find(|m| m["name"] == json!("acc"))
        .and_then(|m| m["value_f64"].as_f64())
        .ok_or("missing acc metric")?;
    assert!((acc_val - 89.5).abs() <= 1e-6);

    let (long_env, long_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "e2e_cancellable_run",
            "command": build_long_running_command(),
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false
        }),
    )?;
    assert!(!long_err);
    assert_eq!(long_env["status"], json!("ok"));
    let cancel_exp_id = long_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing cancel_exp_id")?
        .to_owned();

    let (cancel_env, cancel_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "cancel",
            "exp_id": cancel_exp_id,
            "reason": "e2e_cancel"
        }),
    )?;
    assert!(!cancel_err);
    assert_eq!(cancel_env["data"]["current_status"], json!("cancelled"));

    let (retry_env, retry_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "retry",
            "exp_id": cancel_exp_id
        }),
    )?;
    assert!(!retry_err);
    let retried_exp_id = retry_env["data"]["new_exp_id"]
        .as_str()
        .ok_or("missing new_exp_id on retry")?
        .to_owned();
    assert_ne!(retried_exp_id, cancel_exp_id);

    let (cancel_retry_env, cancel_retry_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "cancel",
            "exp_id": retried_exp_id,
            "reason": "cleanup_after_retry"
        }),
    )?;
    assert!(!cancel_retry_err);
    assert_eq!(
        cancel_retry_env["data"]["current_status"],
        json!("cancelled")
    );

    let (bad_id_env, bad_id_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "status",
            "exp_id": "../etc/passwd"
        }),
    )?;
    assert!(bad_id_err);
    assert_eq!(bad_id_env["status"], json!("error"));
    assert_eq!(bad_id_env["error"]["code"], json!("PATH_TRAVERSAL_DENIED"));

    let unknown_resp = client.request(
        "tools/call",
        json!({
            "name": "nonexistent_tool",
            "arguments": {}
        }),
    )?;
    assert_eq!(unknown_resp["error"]["code"], json!(-32602));

    let (exit_status, _stderr, line_count, max_env_bytes) = client.finish()?;
    assert!(
        exit_status.success(),
        "server exited non-zero: {exit_status}"
    );
    assert!(line_count >= 14);
    assert!(max_env_bytes > 0 && max_env_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_recovers_orphans_on_startup_and_via_control_tool() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("orphan_recovery")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = SqliteExperimentStore::open(&db_path)?;
    let ws_id = WorkspaceId::new("default")?;
    store.ensure_workspace(&WorkspaceRecord {
        workspace_id: ws_id.clone(),
        root_path: ws.path().to_string_lossy().into_owned(),
        config_version: CONFIG_SCHEMA_VERSION,
        created_at_ms: 1_000,
        updated_at_ms: 1_000,
    })?;

    let boot_stale_id = ExperimentId::new("exp_stale_boot_01")?;
    store.create_experiment(&NewExperiment {
        exp_id: boot_stale_id.clone(),
        workspace_id: ws_id.clone(),
        name: "stale_before_boot".to_owned(),
        idempotency_key: None,
        command: build_noisy_metrics_command(),
        cwd_rel: ".".to_owned(),
        env: std::collections::BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms: 1_000,
    })?;
    store.transition_status(&StatusTransition {
        exp_id: boot_stale_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Running,
        reason: "simulated_crash_before_restart".to_owned(),
        exit_code: None,
        os_pid: Some(999_999),
        now_ms: 1_100,
    })?;

    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;

    let (ws_env, ws_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!ws_err);
    assert_eq!(ws_env["data"]["counts"]["orphaned"], json!(1));
    assert_eq!(ws_env["data"]["counts"]["running"], json!(0));

    let manual_stale_id = ExperimentId::new("exp_stale_manual_02")?;
    store.create_experiment(&NewExperiment {
        exp_id: manual_stale_id.clone(),
        workspace_id: ws_id,
        name: "stale_manual".to_owned(),
        idempotency_key: None,
        command: build_noisy_metrics_command(),
        cwd_rel: ".".to_owned(),
        env: std::collections::BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms: 2_000,
    })?;
    store.transition_status(&StatusTransition {
        exp_id: manual_stale_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Running,
        reason: "simulated_manual_stale".to_owned(),
        exit_code: None,
        os_pid: Some(888_888),
        now_ms: 2_100,
    })?;

    let (recover_env, recover_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "recover_orphans",
            "reason": "manual_sweep"
        }),
    )?;
    assert!(!recover_err);
    assert_eq!(
        recover_env["data"]["recovered_exp_ids"],
        json!([manual_stale_id.as_str()])
    );

    let (retry_env, retry_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "retry",
            "exp_id": boot_stale_id.as_str()
        }),
    )?;
    assert!(!retry_err);
    let retried_id = retry_env["data"]["new_exp_id"]
        .as_str()
        .ok_or("missing new_exp_id")?
        .to_owned();
    let final_env = wait_for_terminal_status(&mut client, &retried_id, Duration::from_secs(15))?;
    assert_eq!(final_env["data"]["current_status"], json!("succeeded"));

    let (exit_status, stderr, _, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(stderr.contains("recovered 1 stale running experiment"));
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_invalid_config_fails_closed_with_zero_stdout() -> Result<(), Box<dyn Error>> {
    let bin = env!("CARGO_BIN_EXE_siftrun-mcp");

    let ws_bad_ver = TempWorkspace::new("invalid_ver")?;
    std::fs::write(
        ws_bad_ver.path().join("siftrun.toml"),
        "config_version = 99\nworkspace_id = \"bad_ver\"\n",
    )?;
    let out_bad_ver = Command::new(bin)
        .arg("--workspace")
        .arg(ws_bad_ver.path())
        .stdin(Stdio::null())
        .output()?;
    assert!(!out_bad_ver.status.success());
    assert!(out_bad_ver.stdout.is_empty());
    assert!(!out_bad_ver.stderr.is_empty());

    let ws_missing_ver = TempWorkspace::new("missing_ver")?;
    std::fs::write(
        ws_missing_ver.path().join("siftrun.toml"),
        "workspace_id = \"missing_ver\"\n",
    )?;
    let out_missing_ver = Command::new(bin)
        .arg("--workspace")
        .arg(ws_missing_ver.path())
        .stdin(Stdio::null())
        .output()?;
    assert!(!out_missing_ver.status.success());
    assert!(out_missing_ver.stdout.is_empty());

    let ws_trav = TempWorkspace::new("cfg_traversal")?;
    std::fs::write(
        ws_trav.path().join("siftrun.toml"),
        "config_version = 1\nworkspace_id = \"trav\"\ndb_rel_path = \"../escape.sqlite3\"\n",
    )?;
    let out_trav = Command::new(bin)
        .arg("--workspace")
        .arg(ws_trav.path())
        .stdin(Stdio::null())
        .output()?;
    assert!(!out_trav.status.success());
    assert!(out_trav.stdout.is_empty());

    let ws_missing_explicit = TempWorkspace::new("missing_explicit")?;
    let out_missing_explicit = Command::new(bin)
        .arg("--workspace")
        .arg(ws_missing_explicit.path())
        .arg("--config")
        .arg("missing.toml")
        .stdin(Stdio::null())
        .output()?;
    assert!(!out_missing_explicit.status.success());
    assert!(out_missing_explicit.stdout.is_empty());

    let out_unknown_flag = Command::new(bin)
        .arg("--unsupported-flag")
        .stdin(Stdio::null())
        .output()?;
    assert!(!out_unknown_flag.status.success());
    assert!(out_unknown_flag.stdout.is_empty());
    Ok(())
}

#[test]
fn mcp_stdio_help_version_env_workspace_and_immediate_eof_keep_stdout_clean()
-> Result<(), Box<dyn Error>> {
    let bin = env!("CARGO_BIN_EXE_siftrun-mcp");

    let out_help = Command::new(bin)
        .arg("--help")
        .stdin(Stdio::null())
        .output()?;
    assert!(out_help.status.success());
    assert!(out_help.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out_help.stderr).contains("--workspace"));

    let out_version = Command::new(bin)
        .arg("--version")
        .stdin(Stdio::null())
        .output()?;
    assert!(out_version.status.success());
    assert!(out_version.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out_version.stderr).contains("siftrun-mcp"));

    let ws_eof = TempWorkspace::new("immediate_eof")?;
    let out_eof = Command::new(bin)
        .arg("--workspace")
        .arg(ws_eof.path())
        .stdin(Stdio::null())
        .output()?;
    assert!(out_eof.status.success());
    assert!(out_eof.stdout.is_empty());

    let ws_env = TempWorkspace::new("env_workspace")?;
    let mut client = McpStdioClient::spawn(ws_env.path(), &[], true)?;
    let _ = client.initialize()?;
    let (status_env, status_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!status_err);
    assert_eq!(status_env["data"]["workspace_id"], json!("default"));
    let (exit_status, _, _, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_enforces_4096_byte_envelope_bound_under_oversized_logs() -> Result<(), Box<dyn Error>>
{
    let ws = TempWorkspace::new("oversized_envelope")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = SqliteExperimentStore::open(&db_path)?;
    let ws_id = WorkspaceId::new("default")?;
    store.ensure_workspace(&WorkspaceRecord {
        workspace_id: ws_id.clone(),
        root_path: ws.path().to_string_lossy().into_owned(),
        config_version: CONFIG_SCHEMA_VERSION,
        created_at_ms: 1_000,
        updated_at_ms: 1_000,
    })?;

    let exp_id = ExperimentId::new("exp_huge_stdio_01")?;
    store.create_experiment(&NewExperiment {
        exp_id: exp_id.clone(),
        workspace_id: ws_id,
        name: "huge_stdio_logs".to_owned(),
        idempotency_key: None,
        command: build_noisy_metrics_command(),
        cwd_rel: ".".to_owned(),
        env: std::collections::BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms: 1_000,
    })?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_huge_stdio_01.raw.log")?;
    for seq in 1..=80u64 {
        let content = format!("seq={seq:03} payload={}", "Q".repeat(200));
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: content.len(),
            compacted_bytes: content.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: content,
            artifact_ref: Some(artifact_ref.clone()),
            created_at_ms: 1_000 + i64::try_from(seq).unwrap_or(0),
        })?;
    }

    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;
    let (log_env, log_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp_id.as_str(),
            "mode": "tail",
            "limit": 100
        }),
    )?;
    assert!(!log_err);
    assert_eq!(log_env["status"], json!("ok"));
    assert_eq!(log_env["truncated"], json!(true));
    assert!(
        log_env["truncation_meta"]["total_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 4096
    );
    assert_eq!(
        log_env["truncation_meta"]["artifact_ref"],
        json!(artifact_ref.as_str())
    );

    let (exit_status, _, _, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(max_bytes > 3000 && max_bytes <= MAX_ENVELOPE_BYTES);
    eprintln!("mcp_stdio_oversized_max_envelope_bytes={max_bytes}");
    Ok(())
}

#[test]
fn mcp_stdio_require_audit_true_blocks_submit_with_noop_auditor() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("require_audit")?;
    std::fs::write(
        ws.path().join("siftrun.toml"),
        "config_version = 1\nworkspace_id = \"strict_lab\"\nrequire_audit = true\n",
    )?;

    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;

    let (ws_env, ws_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!ws_err);
    assert_eq!(ws_env["status"], json!("degraded"));
    assert_eq!(ws_env["data"]["workspace_id"], json!("strict_lab"));

    let (submit_env, submit_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "strict_blocked_run",
            "command": build_noisy_metrics_command(),
            "target": { "kind": "local" },
            "run_audit": true
        }),
    )?;
    assert!(submit_err);
    assert_eq!(submit_env["status"], json!("error"));
    assert_eq!(submit_env["error"]["code"], json!("AUDITOR_UNAVAILABLE"));

    let (exit_status, _, _, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

fn build_compact_metrics_command() -> Vec<String> {
    if let Some(python) = find_python_binary() {
        let script = concat!(
            "import sys;",
            "sys.stdout.write('eval_loss=0.412 acc=89.5%\\n');",
            "sys.stdout.write('step=200 epoch=2 loss=nan\\n');",
            "sys.stdout.flush()"
        );
        return vec![python, "-c".to_owned(), script.to_owned()];
    }

    #[cfg(unix)]
    {
        vec![
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            "printf 'eval_loss=0.412 acc=89.5%%\\nstep=200 epoch=2 loss=nan\\n'".to_owned(),
        ]
    }

    #[cfg(windows)]
    {
        vec![
            "powershell.exe".to_owned(),
            "-NoProfile".to_owned(),
            "-NonInteractive".to_owned(),
            "-Command".to_owned(),
            "[Console]::Out.WriteLine('eval_loss=0.412 acc=89.5%'); [Console]::Out.WriteLine('step=200 epoch=2 loss=nan')".to_owned(),
        ]
    }
}

#[test]
fn mcp_stdio_wait_secs_contract_and_compact_json_metrics() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("wait_secs_compact_json")?;
    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;

    let (bad_submit_env, bad_submit_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "invalid_wait_run",
            "command": build_compact_metrics_command(),
            "target": { "kind": "local" },
            "run_audit": false,
            "wait_secs": 61
        }),
    )?;
    assert!(bad_submit_err);
    assert_eq!(bad_submit_env["status"], json!("error"));
    assert_eq!(bad_submit_env["error"]["code"], json!("INVALID_INPUT"));

    let (submit_env, submit_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "compact_metrics_run",
            "command": build_compact_metrics_command(),
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "wait_secs": 0
        }),
    )?;
    assert!(!submit_err, "exp_submit(wait_secs=0) failed: {submit_env}");
    assert_eq!(submit_env["status"], json!("ok"));
    let submit_data = submit_env["data"]
        .as_object()
        .ok_or("missing exp_submit data object")?;
    assert_eq!(submit_data.get("deduplicated"), Some(&json!(false)));
    assert!(!submit_data.contains_key("audit_summary"));
    assert!(!submit_data.contains_key("exit_code"));
    assert!(!submit_data.contains_key("summary"));
    let exp_id = submit_data
        .get("exp_id")
        .and_then(Value::as_str)
        .ok_or("missing exp_id")?
        .to_owned();

    let (bad_ctrl_env, bad_ctrl_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "status",
            "exp_id": exp_id,
            "wait_secs": 61
        }),
    )?;
    assert!(bad_ctrl_err);
    assert_eq!(bad_ctrl_env["status"], json!("error"));
    assert_eq!(bad_ctrl_env["error"]["code"], json!("INVALID_INPUT"));

    let (ok_ctrl_env, ok_ctrl_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "status",
            "exp_id": exp_id,
            "wait_secs": 0
        }),
    )?;
    assert!(
        !ok_ctrl_err,
        "exp_control(wait_secs=0) failed: {ok_ctrl_env}"
    );
    let ctrl_data = ok_ctrl_env["data"]
        .as_object()
        .ok_or("missing exp_control data object")?;
    assert!(!ctrl_data.contains_key("new_exp_id"));
    assert!(!ctrl_data.contains_key("recovered_exp_ids"));
    assert!(!ctrl_data.contains_key("audit_summary"));
    assert!(!ctrl_data.contains_key("summary"));

    let final_status = wait_for_terminal_status(&mut client, &exp_id, Duration::from_secs(15))?;
    assert_eq!(final_status["data"]["current_status"], json!("succeeded"));
    assert_eq!(final_status["data"]["exit_code"], json!(0));

    let (metrics_env, metrics_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp_id,
            "mode": "metrics",
            "metric_names": ["eval_loss", "acc", "loss"]
        }),
    )?;
    assert!(
        !metrics_err,
        "log_and_metrics(metrics) failed: {metrics_env}"
    );
    let metrics_data = metrics_env["data"]
        .as_object()
        .ok_or("missing log_and_metrics data object")?;
    assert!(metrics_data.get("log_lines").is_some_and(Value::is_array));
    let metrics = metrics_data
        .get("metrics")
        .and_then(Value::as_array)
        .ok_or("missing metrics array")?;

    let eval_loss = metrics
        .iter()
        .find(|m| m["name"] == json!("eval_loss"))
        .and_then(Value::as_object)
        .ok_or("missing eval_loss metric")?;
    let eval_loss_val = eval_loss
        .get("value_f64")
        .and_then(Value::as_f64)
        .ok_or("missing eval_loss value_f64")?;
    assert!((eval_loss_val - 0.412).abs() <= 1e-6);
    assert!(!eval_loss.contains_key("step"));
    assert!(!eval_loss.contains_key("epoch"));
    assert!(!eval_loss.contains_key("special_value"));
    assert!(!eval_loss.contains_key("unit"));
    assert!(!eval_loss.contains_key("is_anomaly"));

    let acc = metrics
        .iter()
        .find(|m| m["name"] == json!("acc"))
        .and_then(Value::as_object)
        .ok_or("missing acc metric")?;
    let acc_val = acc
        .get("value_f64")
        .and_then(Value::as_f64)
        .ok_or("missing acc value_f64")?;
    assert!((acc_val - 89.5).abs() <= 1e-6);
    assert_eq!(acc.get("unit"), Some(&json!("%")));
    assert!(!acc.contains_key("special_value"));
    assert!(!acc.contains_key("is_anomaly"));

    let nan_loss = metrics
        .iter()
        .find(|m| m["name"] == json!("loss"))
        .and_then(Value::as_object)
        .ok_or("missing loss NaN metric")?;
    assert_eq!(nan_loss.get("step"), Some(&json!(200)));
    assert_eq!(nan_loss.get("epoch"), Some(&json!(2)));
    assert_eq!(nan_loss.get("special_value"), Some(&json!("nan")));
    assert_eq!(nan_loss.get("is_anomaly"), Some(&json!(true)));
    assert!(!nan_loss.contains_key("value_f64"));
    assert!(!nan_loss.contains_key("unit"));

    let (exit_status, _, _, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn exp_submit_omitted_target_defaults_to_local_and_returns_inline_summary()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("default_local_target")?;
    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;

    let list_resp = client.request("tools/list", json!({}))?;
    let list_result = list_resp.get("result").ok_or("missing tools/list result")?;
    let list_result_json = serde_json::to_string(list_result)?;
    assert_eq!(
        list_result_json.len(),
        4922,
        "live tools/list result drifted from 4922 bytes: {}",
        list_result_json.len()
    );
    assert!(
        list_result_json.len() <= MAX_TOOLS_LIST_BYTES,
        "tools/list serialized bytes {} exceeded {}B",
        list_result_json.len(),
        MAX_TOOLS_LIST_BYTES
    );
    let tools = list_result["tools"]
        .as_array()
        .ok_or("tools/list result.tools is not an array")?;
    let exp_submit_tool = tools
        .iter()
        .find(|t| t["name"] == json!("exp_submit"))
        .ok_or("missing exp_submit in tools/list")?;
    let submit_required = exp_submit_tool["inputSchema"]
        .get("required")
        .and_then(Value::as_array)
        .ok_or("exp_submit missing required array")?;
    assert!(submit_required.contains(&json!("name")));
    assert!(submit_required.contains(&json!("command")));
    assert!(!submit_required.contains(&json!("target")));
    assert_eq!(submit_required.len(), 2);
    let target_variants = exp_submit_tool["inputSchema"]["properties"]["target"]["oneOf"]
        .as_array()
        .ok_or("exp_submit target missing oneOf variants")?;
    assert_eq!(target_variants.len(), 2);

    let (submit_env, submit_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "e2e_default_local_target",
            "command": build_noisy_metrics_command(),
            "wait_secs": 10,
            "run_audit": false
        }),
    )?;
    assert!(
        !submit_err,
        "exp_submit without target failed: {submit_env}"
    );
    assert_eq!(submit_env["status"], json!("ok"));
    assert_eq!(submit_env["data"]["status"], json!("succeeded"));
    assert_eq!(submit_env["data"]["exit_code"], json!(0));
    assert_eq!(submit_env["data"]["deduplicated"], json!(false));

    let summary = submit_env["data"]["summary"]
        .as_object()
        .ok_or("exp_submit response missing inline summary")?;
    assert!(
        summary
            .get("compression")
            .and_then(|c| c.get("raw_bytes"))
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0
    );
    assert!(
        summary
            .get("artifact_ref")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
    );
    let metrics = summary
        .get("metrics")
        .and_then(Value::as_array)
        .ok_or("inline summary missing metrics array")?;
    let loss_val = metrics
        .iter()
        .find(|m| m["name"] == json!("loss"))
        .and_then(|m| m["value_f64"].as_f64())
        .ok_or("inline summary missing loss metric")?;
    assert!((loss_val - 0.412).abs() <= 1e-6);

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(
        exit_status.success(),
        "server exited non-zero: {exit_status}"
    );
    assert!(line_count >= 3);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

fn toml_quoted_string(raw: &str) -> String {
    let escaped = raw.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

#[test]
fn mcp_stdio_tools_list_contract_wait45_and_runtime_env_budget() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("tools_list_contract")?;
    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let init_resp = client.initialize()?;
    let init_result = init_resp.get("result").ok_or("missing initialize result")?;
    let instructions = init_result["instructions"]
        .as_str()
        .ok_or("missing initialize.result.instructions")?;
    assert!(
        instructions.len() <= MAX_SERVER_INSTRUCTIONS_BYTES,
        "instructions length {} exceeded {}B",
        instructions.len(),
        MAX_SERVER_INSTRUCTIONS_BYTES
    );
    assert!(instructions.contains("wait_secs<=45"));
    assert!(instructions.contains("include_runtime_env"));
    assert!(instructions.contains("include_repro_brief"));

    let list_resp = client.request("tools/list", json!({}))?;
    let list_result = list_resp.get("result").ok_or("missing tools/list result")?;
    let list_result_json = serde_json::to_string(list_result)?;
    assert_eq!(
        list_result_json.len(),
        4922,
        "live tools/list result drifted from 4922 bytes: {}",
        list_result_json.len()
    );
    assert!(
        list_result_json.len() <= MAX_TOOLS_LIST_BYTES,
        "tools/list serialized bytes {} exceeded {}B",
        list_result_json.len(),
        MAX_TOOLS_LIST_BYTES
    );
    assert!(list_result_json.contains("wait_secs<=45"));
    assert!(list_result_json.contains("include_runtime_env"));

    let tools = list_result["tools"]
        .as_array()
        .ok_or("tools/list result.tools is not an array")?;
    let workspace_status = tools
        .iter()
        .find(|t| t["name"] == json!("workspace_status"))
        .ok_or("missing workspace_status in tools/list")?;
    let runtime_prop = &workspace_status["inputSchema"]["properties"]["include_runtime_env"];
    assert!(runtime_prop.is_object());
    let brief_prop = &workspace_status["inputSchema"]["properties"]["include_repro_brief"];
    assert!(brief_prop.is_object());
    assert!(
        brief_prop["description"]
            .as_str()
            .is_some_and(|d| d.contains("compaction brief"))
    );
    assert!(
        workspace_status["description"]
            .as_str()
            .is_some_and(|d| d.contains("include_runtime_env"))
    );

    let exp_submit = tools
        .iter()
        .find(|t| t["name"] == json!("exp_submit"))
        .ok_or("missing exp_submit in tools/list")?;
    assert!(
        exp_submit["description"]
            .as_str()
            .is_some_and(|d| d.contains("wait_secs<=45"))
    );
    assert!(
        exp_submit["inputSchema"]["properties"]["wait_secs"]["description"]
            .as_str()
            .is_some_and(|d| d.contains("wait_secs<=45"))
    );

    let exp_control = tools
        .iter()
        .find(|t| t["name"] == json!("exp_control"))
        .ok_or("missing exp_control in tools/list")?;
    assert!(
        exp_control["description"]
            .as_str()
            .is_some_and(|d| d.contains("wait_secs<=45"))
    );
    assert!(
        exp_control["inputSchema"]["properties"]["wait_secs"]["description"]
            .as_str()
            .is_some_and(|d| d.contains("wait_secs<=45"))
    );

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(line_count >= 2);
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_workspace_status_runtime_env_probe_and_cache() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("runtime_env_probe")?;
    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;

    let (default_env, default_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!default_err);
    assert_eq!(default_env["status"], json!("ok"));
    assert!(
        default_env["data"]
            .get("runtime_env")
            .is_none_or(Value::is_null)
    );

    let (first_env, first_err) = {
        let _probe_guard = RUNTIME_ENV_PROBE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        client.call_tool("workspace_status", json!({ "include_runtime_env": true }))?
    };
    assert!(!first_err);
    let first_snapshot = first_env["data"]
        .get("runtime_env")
        .filter(|value| value.is_object())
        .ok_or("missing runtime_env snapshot")?;
    assert!(
        first_snapshot["python_version"]
            .as_str()
            .is_some_and(|value| !value.trim().is_empty()),
        "runtime_env missing python_version: {first_snapshot}"
    );

    let (second_env, second_err) =
        client.call_tool("workspace_status", json!({ "include_runtime_env": true }))?;
    assert!(!second_err);
    let second_snapshot = second_env["data"]
        .get("runtime_env")
        .filter(|value| value.is_object())
        .ok_or("missing cached runtime_env snapshot")?;
    assert_eq!(first_snapshot, second_snapshot);

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(line_count >= 4);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_exp_submit_inline_probe_auto_skip_and_audit_dedup() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("audit_dedup_inline_probe")?;
    let python = find_python_binary().ok_or("python interpreter not found")?;
    std::fs::write(ws.path().join("train.py"), "print('step=1 loss=0.5')\n")?;
    let auditor_script = "import sys; open(sys.argv[sys.argv.index('--response') + 1], 'w').write('{\"ok\":true,\"result\":{}}')";
    let config = [
        "config_version = 1".to_owned(),
        "workspace_id = \"audit_dedup_lab\"".to_owned(),
        "[auditor]".to_owned(),
        "kind = \"manusift\"".to_owned(),
        format!("executable = {}", toml_quoted_string(&python)),
        format!(
            "prefix_args = [\"-c\", {}]",
            toml_quoted_string(auditor_script)
        ),
        "timeout_ms = 10000".to_owned(),
    ]
    .join("\n");
    std::fs::write(ws.path().join("siftrun.toml"), config)?;

    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;

    let (probe_env, probe_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "inline_probe_run",
            "command": [python.as_str(), "-c", "print('probe_ok')"],
            "wait_secs": 10
        }),
    )?;
    assert!(!probe_err, "inline probe submit failed: {probe_env}");
    assert_eq!(probe_env["status"], json!("ok"));
    assert_eq!(probe_env["data"]["status"], json!("succeeded"));
    assert!(
        probe_env["data"]
            .get("audit_summary")
            .is_none_or(Value::is_null)
    );

    let (first_env, first_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "train_script_first",
            "command": [python.as_str(), "train.py"],
            "wait_secs": 10
        }),
    )?;
    assert!(!first_err, "first script submit failed: {first_env}");
    assert_eq!(first_env["status"], json!("ok"));
    assert_eq!(first_env["data"]["status"], json!("succeeded"));
    let first_audit = first_env["data"]
        .get("audit_summary")
        .filter(|value| value.is_object())
        .ok_or("first real script submit missing audit_summary")?;
    assert_eq!(first_audit["auditor_id"], json!("manusift"));
    assert_eq!(first_audit["verdict"], json!("pass"));

    let (second_env, second_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "train_script_second",
            "command": [python.as_str(), "train.py"],
            "wait_secs": 10
        }),
    )?;
    assert!(!second_err, "second script submit failed: {second_env}");
    assert_eq!(second_env["status"], json!("ok"));
    assert_eq!(second_env["data"]["status"], json!("succeeded"));
    assert!(
        second_env["data"]
            .get("audit_summary")
            .is_none_or(Value::is_null),
        "second unchanged submit should omit audit_summary: {second_env}"
    );
    assert!(
        second_env["data"]["next_hint"]
            .as_str()
            .is_some_and(|hint| hint.contains("audit unchanged")),
        "second unchanged submit missing audit unchanged hint: {second_env}"
    );

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(line_count >= 4);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_artifact_delta_and_artifacts_query_mode_end_to_end() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("artifact_delta_e2e")?;
    let python = find_python_binary().ok_or("python interpreter not found")?;
    let script = concat!(
        "import json, pathlib\n",
        "pathlib.Path('model.pt').write_bytes(b'\\x00\\x01\\x02checkpoint-binary\\xff\\xfe')\n",
        "pathlib.Path('metrics.json').write_text(json.dumps({'step': 10, 'loss': 0.125, 'status': 'converged'}), encoding='utf-8')\n",
    );
    std::fs::write(ws.path().join("train.py"), script)?;
    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;

    let list_resp = client.request("tools/list", json!({}))?;
    let list_result = list_resp.get("result").ok_or("missing tools/list result")?;
    let list_result_json = serde_json::to_string(list_result)?;
    assert_eq!(
        list_result_json.len(),
        4922,
        "live tools/list result drifted from 4922 bytes: {}",
        list_result_json.len()
    );
    assert!(
        list_result_json.len() <= MAX_TOOLS_LIST_BYTES,
        "tools/list serialized bytes {} exceeded {}B",
        list_result_json.len(),
        MAX_TOOLS_LIST_BYTES
    );
    let listed_tools = list_result["tools"]
        .as_array()
        .ok_or("tools/list result.tools is not an array")?;
    assert_eq!(listed_tools.len(), 4);

    let (default_ws, default_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!default_err);
    assert!(
        default_ws["data"]
            .get("artifacts_tree")
            .is_none_or(Value::is_null)
    );

    let (submit_env, submit_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "artifact_capture_e2e",
            "command": [python.as_str(), "train.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "capture_artifacts": { "max_entries": 16 },
            "wait_secs": 30
        }),
    )?;
    assert!(!submit_err, "artifact capture submit failed: {submit_env}");
    assert_eq!(submit_env["status"], json!("ok"));
    assert_eq!(submit_env["data"]["status"], json!("succeeded"));
    let exp_id = submit_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp_id")?
        .to_owned();
    let delta = submit_env["data"]["artifact_delta"]
        .as_object()
        .ok_or_else(|| format!("missing artifact_delta in {submit_env}"))?;
    assert_eq!(delta["exp_id"], json!(exp_id));
    assert!(
        delta["total_bytes_delta"]
            .as_i64()
            .is_some_and(|value| value > 0)
    );
    let entries = delta["entries"]
        .as_array()
        .ok_or("artifact_delta entries missing")?;
    assert!(entries.len() >= 2);
    let mut paths = Vec::new();
    for entry in entries {
        let path_rel = entry["path_rel"]
            .as_str()
            .ok_or("artifact entry missing path_rel")?;
        paths.push(path_rel.to_owned());
        assert!(entry.get("text_excerpt").is_none());
        let sha256 = entry["sha256"]
            .as_str()
            .ok_or("artifact entry missing sha256")?;
        assert_eq!(sha256.len(), 64);
        assert!(sha256.bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert_eq!(entry["change_kind"], json!("created"));
    }
    assert!(paths.iter().any(|path| path == "model.pt"));
    assert!(paths.iter().any(|path| path == "metrics.json"));
    let model_entry = entries
        .iter()
        .find(|entry| entry["path_rel"] == json!("model.pt"))
        .ok_or("model.pt missing from artifact_delta")?;
    assert_eq!(model_entry["is_text"], json!(false));
    let metrics_entry = entries
        .iter()
        .find(|entry| entry["path_rel"] == json!("metrics.json"))
        .ok_or("metrics.json missing from artifact_delta")?;
    assert_eq!(metrics_entry["is_text"], json!(true));

    let (status_env, status_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "status",
            "exp_id": exp_id
        }),
    )?;
    assert!(!status_err);
    assert_eq!(status_env["data"]["current_status"], json!("succeeded"));
    assert!(status_env["data"]["artifact_delta"].is_object());

    let expected_artifact_ref = format!(".siftrun/snapshots/{exp_id}.post.tsv");
    let (artifacts_env, artifacts_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp_id,
            "mode": "artifacts",
            "limit": 20
        }),
    )?;
    assert!(!artifacts_err, "artifacts list failed: {artifacts_env}");
    assert_eq!(artifacts_env["status"], json!("ok"));
    assert_eq!(
        artifacts_env["data"]["artifact_ref"],
        json!(expected_artifact_ref)
    );
    let returned_artifacts = artifacts_env["data"]["artifacts"]
        .as_array()
        .ok_or("artifacts list missing artifacts array")?;
    assert!(returned_artifacts.len() >= 2);
    let returned_metrics = returned_artifacts
        .iter()
        .find(|entry| entry["path_rel"] == json!("metrics.json"))
        .ok_or("metrics.json missing from artifacts list")?;
    assert!(
        returned_metrics["text_excerpt"]
            .as_str()
            .is_some_and(|excerpt| excerpt.contains("converged"))
    );

    let (search_env, search_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp_id,
            "mode": "artifacts",
            "query": "converged",
            "limit": 20
        }),
    )?;
    assert!(!search_err, "artifacts search failed: {search_env}");
    assert_eq!(search_env["status"], json!("ok"));
    let hits = search_env["data"]["artifacts"]
        .as_array()
        .ok_or("artifacts search missing artifacts array")?;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["path_rel"], json!("metrics.json"));
    assert_eq!(
        search_env["data"]["artifact_ref"],
        json!(expected_artifact_ref)
    );

    let (tree_env, tree_err) = client.call_tool(
        "workspace_status",
        json!({ "include_artifacts_tree": true }),
    )?;
    assert!(!tree_err, "workspace tree failed: {tree_env}");
    let tree = tree_env["data"]["artifacts_tree"]
        .as_array()
        .ok_or("workspace_status missing artifacts_tree")?;
    assert!(!tree.is_empty() && tree.len() <= 40);
    let tree_paths: Vec<&str> = tree
        .iter()
        .filter_map(|entry| entry["path_rel"].as_str())
        .collect();
    assert!(tree_paths.contains(&"model.pt"));
    assert!(tree_paths.contains(&"metrics.json"));
    for entry in tree {
        assert!(entry.get("text_excerpt").is_none());
    }

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(line_count >= 8);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_compaction_restart_repro_brief_stage3_r3_e2e() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("compaction_repro_brief_r3")?;
    let python = find_python_binary().ok_or("python interpreter not found")?;
    let train_script = concat!(
        "import pathlib\n",
        "for directory in ['checkpoints', 'samples', 'results']:\n",
        "    pathlib.Path(directory).mkdir(parents=True, exist_ok=True)\n",
        "pathlib.Path('checkpoints/model.pt').write_bytes(b'\\x00\\x01checkpoint-binary\\xff\\xfe')\n",
        "pathlib.Path('samples/sample.png').write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + b'\\x00' * 16)\n",
        "pathlib.Path('results/summary.json').write_text('{\\\"status\\\":\\\"ok\\\"}', encoding='utf-8')\n",
        "for step, loss in [(1, 0.45), (2, 0.32), (3, 0.2118)]:\n",
        "    print(f'step={step} epoch=1 loss={loss}', flush=True)\n",
    );
    std::fs::write(ws.path().join("train_r3.py"), train_script)?;
    let fail_script = concat!(
        "import sys\n",
        "sys.stderr.write('boom failure\\n')\n",
        "sys.exit(1)\n",
    );
    std::fs::write(ws.path().join("fail_r3.py"), fail_script)?;

    let mut first_client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = first_client.initialize()?;
    let (ok_env, ok_err) = first_client.call_tool(
        "exp_submit",
        json!({
            "name": "train_r3_ok",
            "command": [python.as_str(), "train_r3.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "capture_artifacts": { "max_entries": 16 },
            "wait_secs": 30
        }),
    )?;
    assert!(!ok_err, "succeeded training submit failed: {ok_env}");
    assert_eq!(ok_env["status"], json!("ok"));
    assert_eq!(ok_env["data"]["status"], json!("succeeded"));
    let ok_exp_id = ok_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing succeeded exp_id")?
        .to_owned();
    let (fail_env, fail_err) = first_client.call_tool(
        "exp_submit",
        json!({
            "name": "train_r3_failed",
            "command": [python.as_str(), "fail_r3.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "wait_secs": 30
        }),
    )?;
    assert!(!fail_err, "failed training submit failed: {fail_env}");
    assert_eq!(fail_env["status"], json!("ok"));
    assert_eq!(fail_env["data"]["status"], json!("failed"));
    let fail_exp_id = fail_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing failed exp_id")?
        .to_owned();
    let (first_exit, _first_stderr, first_lines, first_max_bytes) = first_client.finish()?;
    assert!(first_exit.success());
    assert!(first_lines >= 3);
    assert!(first_max_bytes > 0 && first_max_bytes <= MAX_ENVELOPE_BYTES);

    let mut fresh_client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let init_resp = fresh_client.initialize()?;
    let instructions = init_resp["result"]["instructions"]
        .as_str()
        .ok_or("missing fresh initialize instructions")?;
    assert!(instructions.len() <= MAX_SERVER_INSTRUCTIONS_BYTES);
    assert!(instructions.contains("include_repro_brief"));

    let list_resp = fresh_client.request("tools/list", json!({}))?;
    let list_result = list_resp
        .get("result")
        .ok_or("missing fresh tools/list result")?;
    let list_result_json = serde_json::to_string(list_result)?;
    assert_eq!(list_result_json.len(), 4922);
    assert!(list_result_json.len() <= MAX_TOOLS_LIST_BYTES);
    let listed_tools = list_result["tools"]
        .as_array()
        .ok_or("fresh tools/list result.tools is not an array")?;
    assert_eq!(listed_tools.len(), 4);
    let ws_tool = listed_tools
        .iter()
        .find(|tool| tool["name"] == json!("workspace_status"))
        .ok_or("missing workspace_status in fresh tools/list")?;
    assert!(ws_tool["inputSchema"]["properties"]["include_repro_brief"].is_object());

    let (brief_env, brief_err) =
        fresh_client.call_tool("workspace_status", json!({ "include_repro_brief": true }))?;
    assert!(
        !brief_err,
        "compaction workspace_status failed: {brief_env}"
    );
    assert_eq!(brief_env["status"], json!("ok"));
    let data = brief_env
        .get("data")
        .ok_or("missing workspace_status data")?;
    let repro_brief = data
        .get("repro_brief")
        .filter(|value| value.is_object())
        .ok_or("missing repro_brief in fresh workspace_status")?;
    let brief_json = serde_json::to_string(repro_brief)?;
    assert!(
        brief_json.len() <= siftrun_core::MAX_REPRO_BRIEF_BYTES,
        "repro_brief exceeded 800B: {}",
        brief_json.len()
    );
    assert_eq!(
        repro_brief["generated_from_schema"],
        json!(SQLITE_SCHEMA_VERSION)
    );
    let best_runs = repro_brief["best_runs"]
        .as_array()
        .ok_or("repro_brief missing best_runs")?;
    assert!(!best_runs.is_empty());
    assert_eq!(best_runs[0]["name"], json!("train_r3_ok"));
    assert_eq!(best_runs[0]["exp_id"], json!(ok_exp_id));
    assert_eq!(best_runs[0]["target_metric"], json!("loss"));
    let best_value = best_runs[0]["best_value"]
        .as_f64()
        .ok_or("best_runs[0] missing best_value")?;
    assert!((best_value - 0.2118).abs() <= 1e-9);
    let latest_artifacts = repro_brief["latest_artifacts"]
        .as_array()
        .ok_or("repro_brief missing latest_artifacts")?;
    let checkpoint = latest_artifacts
        .iter()
        .find(|artifact| artifact["path_rel"] == json!("checkpoints/model.pt"))
        .ok_or("latest_artifacts missing checkpoints/model.pt")?;
    assert_eq!(checkpoint["is_checkpoint"], json!(true));
    let open_failures = repro_brief["open_failures"]
        .as_array()
        .ok_or("repro_brief missing open_failures")?;
    let failed_entry = open_failures
        .iter()
        .find(|failure| failure["name"] == json!("train_r3_failed"))
        .ok_or("open_failures missing train_r3_failed")?;
    assert_eq!(failed_entry["exp_id"], json!(fail_exp_id));
    assert!(
        failed_entry["reason_code"]
            .as_str()
            .is_some_and(|reason| !reason.is_empty())
    );
    assert!(data.get("runtime_env").is_none_or(Value::is_null));
    assert!(data.get("artifacts_tree").is_none_or(Value::is_null));

    let (fresh_exit, _fresh_stderr, fresh_lines, fresh_max_bytes) = fresh_client.finish()?;
    assert!(fresh_exit.success());
    assert_eq!(fresh_lines, 3);
    assert!(fresh_max_bytes > 0 && fresh_max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_artifacts_rollup_r3_delta_and_turn1_workspace_budget_e2e() -> Result<(), Box<dyn Error>>
{
    let ws = TempWorkspace::new("artifacts_rollup_r3_e2e")?;
    let python = find_python_binary().ok_or("python interpreter not found")?;
    for subdir in ["configs", "src", "data", "scripts", "checkpoints"] {
        std::fs::create_dir_all(ws.path().join(subdir))?;
    }
    let train_script = concat!(
        "import pathlib\n",
        "img_dir = pathlib.Path('exps/moons/images')\n",
        "img_dir.mkdir(parents=True, exist_ok=True)\n",
        "for idx in range(200):\n",
        "    (img_dir / f'{idx:04d}.png').write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + f'f{idx:04d}'.encode())\n",
        "pathlib.Path('exps/moons/model.pth').write_bytes(b'\\x00\\x01\\x02model-weights\\xff\\xfe')\n",
        "pathlib.Path('exps/moons/frames.npy').write_bytes(b'\\x93NUMPY\\x01\\x00frames-data')\n",
    );
    std::fs::write(ws.path().join("train.py"), train_script)?;
    std::fs::write(ws.path().join("eval.py"), b"print('eval')\n")?;
    std::fs::write(ws.path().join("README.md"), b"# Diffusion Repo\n")?;
    std::fs::write(
        ws.path().join("pyproject.toml"),
        b"[project]\nname = 'diffusion'\n",
    )?;
    std::fs::write(ws.path().join("metrics.json"), b"{\"loss\": 0.2}\n")?;
    std::fs::write(ws.path().join("checkpoints/model.pth"), [0u8, 1, 2, 3])?;
    for idx in 0..4usize {
        std::fs::write(
            ws.path().join(format!("configs/exp_{idx:02}.yaml")),
            b"lr: 0.001\n",
        )?;
    }
    for idx in 0..6usize {
        std::fs::write(
            ws.path().join(format!("src/layer_{idx:02}.py")),
            b"def forward(x):\n    return x\n",
        )?;
    }
    for idx in 0..10usize {
        std::fs::write(
            ws.path().join(format!("data/sample_{idx:02}.csv")),
            b"x,y\n0.1,0.2\n",
        )?;
    }
    for idx in 0..4usize {
        std::fs::write(
            ws.path().join(format!("scripts/job_{idx:02}.sh")),
            b"#!/bin/sh\necho run\n",
        )?;
    }

    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;

    let (turn1_env, turn1_err) = {
        let _probe_guard = RUNTIME_ENV_PROBE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        client.call_tool(
            "workspace_status",
            json!({
                "include_runtime_env": true,
                "include_artifacts_tree": true,
                "include_repro_brief": true
            }),
        )?
    };
    assert!(!turn1_err, "turn1 workspace_status failed: {turn1_env}");
    assert_eq!(turn1_env["status"], json!("ok"));
    assert_eq!(
        turn1_env["truncated"],
        json!(false),
        "turn1 workspace_status unexpectedly truncated: {turn1_env}"
    );
    let turn1_bytes = serde_json::to_string(&turn1_env)?.len();
    assert!(
        turn1_bytes <= MAX_ENVELOPE_BYTES,
        "turn1 workspace_status exceeded 4096B: {turn1_bytes}B"
    );
    let turn1_tree = turn1_env["data"]["artifacts_tree"]
        .as_array()
        .ok_or("turn1 workspace_status missing artifacts_tree")?;
    assert!(!turn1_tree.is_empty() && turn1_tree.len() <= 16);
    for entry in turn1_tree {
        assert!(entry.get("text_excerpt").is_none());
        assert!(entry.get("sha256").is_none());
        assert!(entry.get("mtime_ms").is_none());
    }
    let turn1_paths: Vec<&str> = turn1_tree
        .iter()
        .filter_map(|entry| entry["path_rel"].as_str())
        .collect();
    assert!(turn1_paths.contains(&"checkpoints/model.pth"));
    assert!(turn1_paths.contains(&"metrics.json"));
    assert!(turn1_paths.contains(&"data/*.csv [10 files]"));
    assert!(turn1_paths.contains(&"src/*.py [6 files]"));

    let (submit_env, submit_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "r3_rollup_e2e",
            "command": [python.as_str(), "train.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "wait_secs": 30
        }),
    )?;
    assert!(!submit_err, "r3 rollup exp_submit failed: {submit_env}");
    assert_eq!(submit_env["status"], json!("ok"));
    assert_eq!(submit_env["truncated"], json!(false));
    assert_eq!(submit_env["data"]["status"], json!("succeeded"));
    let exp_id = submit_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp_id")?
        .to_owned();
    let delta_val = &submit_env["data"]["artifact_delta"];
    assert!(
        delta_val.is_object(),
        "missing artifact_delta in {submit_env}"
    );
    let delta_bytes = serde_json::to_string(delta_val)?.len();
    assert!(
        delta_bytes < 650,
        "r3 inline artifact_delta exceeded 650B: {delta_bytes}B ({delta_val})"
    );
    assert_eq!(delta_val["omitted_entries"], json!(0));
    assert_eq!(delta_val["walk_truncated"], json!(false));
    let delta_entries = delta_val["entries"]
        .as_array()
        .ok_or("missing artifact_delta entries")?;
    assert_eq!(delta_entries.len(), 3);
    let png_rollup = delta_entries
        .iter()
        .find(|entry| entry["path_rel"] == json!("exps/moons/images/*.png [200 files]"))
        .ok_or("missing exps/moons/images/*.png [200 files]")?;
    assert_eq!(png_rollup["change_kind"], json!("created"));
    assert_eq!(png_rollup["size_bytes"], json!(200 * 13));
    assert_eq!(png_rollup["is_text"], json!(false));
    assert!(png_rollup.get("sha256").is_none());
    assert!(png_rollup.get("mtime_ms").is_none());
    assert!(png_rollup.get("text_excerpt").is_none());
    for individual in ["exps/moons/frames.npy", "exps/moons/model.pth"] {
        let entry = delta_entries
            .iter()
            .find(|candidate| candidate["path_rel"] == json!(individual))
            .ok_or_else(|| format!("missing individual entry {individual}"))?;
        let sha = entry["sha256"]
            .as_str()
            .ok_or_else(|| format!("missing sha256 on {individual}"))?;
        assert_eq!(sha.len(), 64);
        assert!(sha.bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert!(entry.get("text_excerpt").is_none());
    }

    let (persisted_env, persisted_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp_id,
            "mode": "artifacts",
            "limit": 100
        }),
    )?;
    assert!(!persisted_err, "artifacts query failed: {persisted_env}");
    let persisted_artifacts = persisted_env["data"]["artifacts"]
        .as_array()
        .ok_or("missing persisted artifacts array")?;
    assert!(
        persisted_artifacts
            .iter()
            .any(|entry| entry["path_rel"] == json!("exps/moons/images/0000.png"))
    );

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert_eq!(line_count, 4);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);

    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = SqliteExperimentStore::open(&db_path)?;
    let sqlite_rows = store.list_run_artifacts(&ExperimentId::new(&exp_id)?, 512)?;
    assert_eq!(sqlite_rows.len(), 202);
    assert!(
        sqlite_rows
            .iter()
            .any(|entry| entry.path_rel == "exps/moons/images/0000.png")
    );
    assert!(
        sqlite_rows
            .iter()
            .any(|entry| entry.path_rel == "exps/moons/images/0199.png")
    );
    assert!(
        sqlite_rows
            .iter()
            .any(|entry| entry.path_rel == "exps/moons/model.pth")
    );
    assert!(
        sqlite_rows
            .iter()
            .any(|entry| entry.path_rel == "exps/moons/frames.npy")
    );
    Ok(())
}

fn run_git_e2e_cmd(dir: &Path, args: &[&str]) -> Result<String, Box<dyn Error>> {
    let output = Command::new("git").args(args).current_dir(dir).output()?;
    if !output.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

#[test]
fn mcp_stdio_compare_multi_run_lineage_and_external_wandb_e2e() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("compare_lineage_e2e")?;
    let python = find_python_binary().ok_or("python interpreter not found")?;

    let train_script = concat!(
        "import argparse\n",
        "p = argparse.ArgumentParser()\n",
        "p.add_argument('--lr', required=True)\n",
        "p.add_argument('--epochs', required=True)\n",
        "p.add_argument('--loss', type=float, required=True)\n",
        "p.add_argument('--acc', type=float, required=True)\n",
        "p.add_argument('--zero', type=float, required=True)\n",
        "a = p.parse_args()\n",
        "print(f'step=10 epoch=1 loss={a.loss} acc={a.acc}% zero_m={a.zero}', flush=True)\n",
    );
    std::fs::write(ws.path().join("train_cmp.py"), train_script)?;

    let expected_short_head = if Command::new("git")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
    {
        let _ = run_git_e2e_cmd(ws.path(), &["init"])?;
        let _ = run_git_e2e_cmd(ws.path(), &["config", "user.name", "SiftRun E2E"])?;
        let _ = run_git_e2e_cmd(ws.path(), &["config", "user.email", "e2e@siftrun.invalid"])?;
        let _ = run_git_e2e_cmd(ws.path(), &["config", "core.autocrlf", "false"])?;
        let _ = run_git_e2e_cmd(ws.path(), &["add", "train_cmp.py"])?;
        let _ = run_git_e2e_cmd(
            ws.path(),
            &["-c", "commit.gpgsign=false", "commit", "-m", "init"],
        )?;
        let full_head = run_git_e2e_cmd(ws.path(), &["rev-parse", "--verify", "HEAD"])?;
        Some(full_head.chars().take(12).collect::<String>())
    } else {
        None
    };

    let wandb_files = ws.path().join("ext_wandb").join("files");
    std::fs::create_dir_all(&wandb_files)?;
    std::fs::write(
        wandb_files.join("wandb-summary.json"),
        r#"{"_step": 10, "val/loss": 0.25, "val/acc": 91.2}"#,
    )?;
    std::fs::write(
        wandb_files.join("config.yaml"),
        "lr:\n  desc: null\n  value: 0.0005\n",
    )?;

    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;

    let list_resp = client.request("tools/list", json!({}))?;
    let list_result = list_resp.get("result").ok_or("missing tools/list result")?;
    let list_result_json = serde_json::to_string(list_result)?;
    assert_eq!(list_result_json.len(), 4922);
    assert!(list_result_json.len() <= MAX_TOOLS_LIST_BYTES);

    let (sub_a, err_a) = client.call_tool(
        "exp_submit",
        json!({
            "name": "cmp_run_a",
            "command": [
                python.as_str(),
                "train_cmp.py",
                "--lr", "1e-3",
                "--epochs", "10",
                "--loss", "0.4",
                "--acc", "80.0",
                "--zero", "0.0"
            ],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "wait_secs": 30
        }),
    )?;
    assert!(!err_a, "submit A failed: {sub_a}");
    assert_eq!(sub_a["data"]["status"], json!("succeeded"));
    let exp_a = sub_a["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp_a")?
        .to_owned();

    let (sub_b, err_b) = client.call_tool(
        "exp_submit",
        json!({
            "name": "cmp_run_b",
            "command": [
                python.as_str(),
                "train_cmp.py",
                "--lr", "3e-4",
                "--epochs", "10",
                "--loss", "0.3",
                "--acc", "88.0",
                "--zero", "2.5"
            ],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "wait_secs": 30
        }),
    )?;
    assert!(!err_b, "submit B failed: {sub_b}");
    assert_eq!(sub_b["data"]["status"], json!("succeeded"));
    let exp_b = sub_b["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp_b")?
        .to_owned();

    let (cmp_env, cmp_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp_a,
            "mode": "compare",
            "compare_exp_ids": [exp_b],
            "external_runs": ["ext_wandb"]
        }),
    )?;
    assert!(!cmp_err, "compare failed: {cmp_env}");
    assert_eq!(cmp_env["status"], json!("ok"));
    let cmp_data = &cmp_env["data"]["compare"];
    assert_eq!(cmp_data["baseline_exp_id"], json!(exp_a));
    assert_eq!(cmp_data["compared_exp_ids"], json!([exp_a, exp_b]));

    let rows = cmp_data["rows"].as_array().ok_or("missing compare rows")?;
    let loss_row = rows
        .iter()
        .find(|row| row["metric_name"] == json!("loss"))
        .ok_or("missing loss row")?;
    let loss_delta_abs = loss_row["values"][1]["delta_abs"]
        .as_f64()
        .ok_or("missing loss delta_abs")?;
    let loss_delta_pct = loss_row["values"][1]["delta_pct"]
        .as_f64()
        .ok_or("missing loss delta_pct")?;
    assert!((loss_delta_abs - (-0.1)).abs() <= 1e-6);
    assert!((loss_delta_pct - (-25.0)).abs() <= 1e-6);

    let acc_row = rows
        .iter()
        .find(|row| row["metric_name"] == json!("acc"))
        .ok_or("missing acc row")?;
    let acc_delta_abs = acc_row["values"][1]["delta_abs"]
        .as_f64()
        .ok_or("missing acc delta_abs")?;
    let acc_delta_pct = acc_row["values"][1]["delta_pct"]
        .as_f64()
        .ok_or("missing acc delta_pct")?;
    assert!((acc_delta_abs - 8.0).abs() <= 1e-6);
    assert!((acc_delta_pct - 10.0).abs() <= 1e-6);

    let zero_row = rows
        .iter()
        .find(|row| row["metric_name"] == json!("zero_m"))
        .ok_or("missing zero_m row")?;
    let zero_delta_abs = zero_row["values"][1]["delta_abs"]
        .as_f64()
        .ok_or("missing zero_m delta_abs")?;
    assert!((zero_delta_abs - 2.5).abs() <= 1e-6);
    assert!(zero_row["values"][1].get("delta_pct").is_none());

    let hp_diff = cmp_data["hyperparam_diff"]
        .as_array()
        .ok_or("missing hyperparam_diff")?;
    let lr_diff = hp_diff
        .iter()
        .find(|d| d["key"] == json!("lr"))
        .ok_or("missing lr diff")?;
    assert_eq!(lr_diff["values"][&exp_a], json!("1e-3"));
    assert_eq!(lr_diff["values"][&exp_b], json!("3e-4"));
    assert!(
        !hp_diff.iter().any(|d| d["key"] == json!("epochs")),
        "identical --epochs arg must be omitted from hyperparam_diff"
    );

    let ext_runs = cmp_data["external_runs"]
        .as_array()
        .ok_or("missing external_runs")?;
    assert_eq!(ext_runs.len(), 1);
    assert_eq!(ext_runs[0]["path"], json!("ext_wandb"));
    assert_eq!(ext_runs[0]["format"], json!("wandb_offline"));
    assert_eq!(ext_runs[0]["status"], json!("ok"));
    assert_eq!(ext_runs[0]["hyperparams"]["lr"], json!("0.0005"));

    let (brief_env, brief_err) =
        client.call_tool("workspace_status", json!({ "include_repro_brief": true }))?;
    assert!(
        !brief_err,
        "workspace_status repro_brief failed: {brief_env}"
    );
    let best_runs = brief_env["data"]["repro_brief"]["best_runs"]
        .as_array()
        .ok_or("missing repro_brief best_runs")?;
    assert!(!best_runs.is_empty());
    if let Some(expected_short) = expected_short_head {
        assert_eq!(best_runs[0]["git_head"], json!(expected_short));
    }

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(line_count >= 6);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_streaming_early_stop_guard_target_reached_and_validation_e2e()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("streaming_guard_e2e")?;
    let python = find_python_binary().ok_or("python interpreter not found")?;

    let train_script = concat!(
        "import time\n",
        "print('step=1 total_loss=0.90', flush=True)\n",
        "print('step=2 total_loss=0.20', flush=True)\n",
        "time.sleep(30)\n",
    );
    std::fs::write(ws.path().join("train_guard.py"), train_script)?;

    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;

    let list_resp = client.request("tools/list", json!({}))?;
    let list_result = list_resp.get("result").ok_or("missing tools/list result")?;
    let list_result_json = serde_json::to_string(list_result)?;
    assert_eq!(list_result_json.len(), 4922);
    assert!(list_result_json.len() <= MAX_TOOLS_LIST_BYTES);
    let tools = list_result["tools"]
        .as_array()
        .ok_or("tools/list missing tools array")?;
    assert_eq!(tools.len(), 4);
    let exp_submit_tool = tools
        .iter()
        .find(|t| t["name"] == json!("exp_submit"))
        .ok_or("missing exp_submit tool")?;
    let guard_props = exp_submit_tool["inputSchema"]["properties"]["guard"]["properties"]
        .as_object()
        .ok_or("missing inline guard properties")?;
    for key in [
        "target_metric",
        "goal",
        "threshold",
        "patience_steps",
        "plateau_epsilon",
        "nan_patience",
    ] {
        assert!(
            guard_props.contains_key(key),
            "exp_submit guard schema missing key {key}"
        );
    }

    let (bad_env, bad_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "bad_guard_e2e",
            "command": [python.as_str(), "train_guard.py"],
            "target": { "kind": "local" },
            "run_audit": false,
            "guard": {
                "target_metric": "   ",
                "goal": "min",
                "threshold": 0.25
            }
        }),
    )?;
    assert!(bad_err);
    assert_eq!(bad_env["status"], json!("error"));
    assert_eq!(bad_env["error"]["code"], json!("INVALID_INPUT"));

    let (ws_before, ws_before_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!ws_before_err);
    assert_eq!(ws_before["data"]["recent_experiments"], json!([]));

    let started = Instant::now();
    let (sub_env, sub_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "guard_e2e_target",
            "command": [python.as_str(), "train_guard.py"],
            "target": { "kind": "local" },
            "timeout_secs": 60,
            "run_audit": false,
            "wait_secs": 30,
            "guard": {
                "target_metric": "total_loss",
                "goal": "min",
                "threshold": 0.25
            }
        }),
    )?;
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(5),
        "live stdio early stop took too long: {elapsed:?}"
    );
    assert!(!sub_err, "exp_submit with guard failed: {sub_env}");
    assert_eq!(sub_env["status"], json!("ok"));
    assert_eq!(sub_env["data"]["status"], json!("succeeded"));
    assert_eq!(sub_env["data"]["exit_code"], json!(0));
    assert_eq!(
        sub_env["data"]["guard_verdict"]["trigger"],
        json!("target_reached")
    );
    let observed = sub_env["data"]["guard_verdict"]["observed_value"]
        .as_f64()
        .ok_or("missing guard_verdict.observed_value")?;
    assert!((observed - 0.20).abs() <= 1e-6);
    assert_eq!(sub_env["data"]["guard_verdict"]["step"], json!(2));
    let exp_id = sub_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp_id")?
        .to_owned();

    let (status_env, status_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "status",
            "exp_id": exp_id
        }),
    )?;
    assert!(!status_err);
    assert_eq!(status_env["data"]["current_status"], json!("succeeded"));
    assert_eq!(
        status_env["data"]["guard_verdict"]["trigger"],
        json!("target_reached")
    );

    let (summary_env, summary_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp_id,
            "mode": "summary"
        }),
    )?;
    assert!(!summary_err);
    assert_eq!(
        summary_env["data"]["guard_verdict"]["trigger"],
        json!("target_reached")
    );

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(line_count >= 7);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_gpu_live_and_queue_control_e2e() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("gpu_live_queue_e2e")?;
    let mut client = McpStdioClient::spawn(ws.path(), &[], false)?;
    let _ = client.initialize()?;

    let list_resp = client.request("tools/list", json!({}))?;
    let list_result = list_resp.get("result").ok_or("missing tools/list result")?;
    let list_result_json = serde_json::to_string(list_result)?;
    assert_eq!(list_result_json.len(), 4922);
    assert!(list_result_json.len() <= MAX_TOOLS_LIST_BYTES);

    let (ws_env, ws_err) = client.call_tool(
        "workspace_status",
        json!({
            "include_gpu_live": true
        }),
    )?;
    assert!(
        !ws_err,
        "workspace_status(include_gpu_live=true) failed: {ws_env}"
    );
    assert_eq!(ws_env["status"], json!("ok"));
    let gpu_live = ws_env["data"]["gpu_live"]
        .as_object()
        .ok_or("missing gpu_live object")?;
    assert!(gpu_live.get("source").and_then(Value::as_str).is_some());
    assert!(gpu_live.get("devices").and_then(Value::as_array).is_some());
    if gpu_live["devices"].as_array().is_some_and(Vec::is_empty) {
        assert!(
            gpu_live
                .get("probe_error")
                .and_then(Value::as_str)
                .is_some()
        );
    }
    assert!(
        !ws.path().join(".siftrun").join("locks").exists(),
        "workspace_status(include_gpu_live=true) must remain read-only"
    );

    let (queue_env, queue_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "queue"
        }),
    )?;
    assert!(!queue_err, "exp_control(action=queue) failed: {queue_env}");
    assert_eq!(queue_env["status"], json!("ok"));
    assert_eq!(queue_env["data"]["action"], json!("queue"));
    assert!(queue_env["data"]["queue"].is_object());

    let (conflict_env, conflict_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "gpu_env_conflict_e2e",
            "command": build_noisy_metrics_command(),
            "env": { "CUDA_VISIBLE_DEVICES": "0" },
            "gpu_policy": { "mode": "auto" },
            "run_audit": false
        }),
    )?;
    assert!(conflict_err);
    assert_eq!(conflict_env["status"], json!("error"));
    assert_eq!(conflict_env["error"]["code"], json!("INVALID_INPUT"));

    let (ws_after, ws_after_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!ws_after_err);
    assert_eq!(ws_after["data"]["counts"]["queued"], json!(0));
    assert_eq!(ws_after["data"]["counts"]["running"], json!(0));

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(exit_status.success());
    assert!(line_count >= 5);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}
