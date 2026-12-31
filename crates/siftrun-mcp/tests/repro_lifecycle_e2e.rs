use std::collections::BTreeSet;
use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use siftrun_core::{
    ENVELOPE_VERSION, ExperimentId, ExperimentStatus, ExperimentStore, MAX_ENVELOPE_BYTES,
    encode_seq_cursor,
};
use siftrun_store::SqliteExperimentStore;

const RPC_TIMEOUT: Duration = Duration::from_secs(30);
const EXPERIMENT_TIMEOUT: Duration = Duration::from_secs(20);
const RUNNING_WAIT_TIMEOUT: Duration = Duration::from_secs(10);
const PAGINATED_CHUNK_COUNT: usize = 12;

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "siftrun_repro_lifecycle_e2e_{label}_{}_{nanos}",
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
        for _ in 0..10 {
            if !self.path.exists() || std::fs::remove_dir_all(&self.path).is_ok() {
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct OrphanChildCleanupGuard {
    flag_path: PathBuf,
    pid: Option<u32>,
    cleaned: bool,
}

impl OrphanChildCleanupGuard {
    fn new(flag_path: PathBuf) -> Self {
        Self {
            flag_path,
            pid: None,
            cleaned: false,
        }
    }

    fn set_pid(&mut self, pid: u32) {
        self.pid = Some(pid);
    }

    fn cleanup_now(&mut self) {
        if self.cleaned {
            return;
        }
        self.cleaned = true;
        let _ = std::fs::remove_file(&self.flag_path);
        if let Some(pid) = self.pid.filter(|&p| p > 0) {
            terminate_pid_best_effort(pid);
        }
    }
}

impl Drop for OrphanChildCleanupGuard {
    fn drop(&mut self) {
        self.cleanup_now();
    }
}

fn terminate_pid_best_effort(pid: u32) {
    #[cfg(windows)]
    {
        let pid_str = pid.to_string();
        let _ = Command::new("taskkill")
            .args(["/PID", &pid_str, "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }

    #[cfg(unix)]
    {
        let neg_pid = format!("-{pid}");
        let pos_pid = pid.to_string();
        let _ = Command::new("kill")
            .args(["-KILL", "--", &neg_pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = Command::new("kill")
            .args(["-KILL", &pos_pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }

    #[cfg(not(any(unix, windows)))]
    let _ = pid;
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
    status_poll_calls: usize,
}

impl McpStdioClient {
    fn spawn(workspace: &Path) -> Result<Self, Box<dyn Error>> {
        let bin = env!("CARGO_BIN_EXE_siftrun-mcp");
        let mut cmd = Command::new(bin);
        cmd.env_remove("SIFTRUN_WORKSPACE")
            .env_remove("SIFTRUN_CONFIG")
            .env_remove("SIFTRUN_AUDITOR_KIND")
            .env_remove("SIFTRUN_AUDITOR_BIN")
            .env_remove("SIFTRUN_AUDITOR_DIR");
        cmd.arg("--workspace")
            .arg(workspace)
            .stdin(Stdio::piped())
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
            status_poll_calls: 0,
        })
    }

    fn status_poll_calls(&self) -> usize {
        self.status_poll_calls
    }

    fn last_raw_stdout_len(&self) -> usize {
        self.raw_stdout_lines.last().map_or(0, String::len)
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
                    "name": "siftrun-repro-lifecycle-e2e",
                    "version": "0.1.0"
                }
            }),
        )?;
        self.notify("notifications/initialized", json!({}))?;
        Ok(resp)
    }

    fn call_tool(&mut self, name: &str, arguments: Value) -> Result<(Value, bool), Box<dyn Error>> {
        if name == "exp_control" && arguments.get("action") == Some(&json!("status")) {
            self.status_poll_calls = self.status_poll_calls.saturating_add(1);
        }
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

    fn kill_abruptly_and_cleanup(
        mut self,
        child_guard: &mut OrphanChildCleanupGuard,
    ) -> Result<(usize, usize), Box<dyn Error>> {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        child_guard.cleanup_now();
        while let Ok(item) = self.stdout_rx.recv_timeout(Duration::from_secs(2)) {
            let line = item.map_err(|err| format!("stdout read error after crash kill: {err}"))?;
            let parsed: Value = serde_json::from_str(&line).map_err(|err| {
                format!("stray non-JSON stdout line on kill: {err}; raw={line:?}")
            })?;
            assert_eq!(parsed.get("jsonrpc"), Some(&json!("2.0")));
            self.raw_stdout_lines.push(line);
        }
        if let Some(handle) = self.stdout_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
        Ok((self.raw_stdout_lines.len(), self.max_envelope_bytes))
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

fn require_python_binary() -> Result<String, Box<dyn Error>> {
    let candidates = if cfg!(windows) {
        ["python", "python3"]
    } else {
        ["python3", "python"]
    };
    for candidate in candidates {
        let ok = Command::new(candidate)
            .args(["-c", "import sys; sys.exit(0)"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false);
        if ok {
            return Ok(candidate.to_owned());
        }
    }
    Err("python3 or python is required to run repro_lifecycle_e2e".into())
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
                "timed out waiting for experiment {exp_id} to reach terminal status; last={status}"
            )
            .into());
        }
        std::thread::sleep(Duration::from_millis(40));
    }
}

fn wait_for_running_with_pid(
    client: &mut McpStdioClient,
    db_path: &Path,
    exp_id: &str,
    timeout: Duration,
) -> Result<u32, Box<dyn Error>> {
    let exp_id_typed = ExperimentId::new(exp_id)?;
    let deadline = Instant::now() + timeout;
    loop {
        let (env, is_err) = client.call_tool(
            "exp_control",
            json!({
                "action": "status",
                "exp_id": exp_id
            }),
        )?;
        assert!(
            !is_err,
            "exp_control(status) failed while polling running: {env}"
        );
        let status = env["data"]["current_status"]
            .as_str()
            .ok_or("missing current_status")?;
        if status == "running" {
            let store = SqliteExperimentStore::open(db_path)?;
            if let Some(rec) = store.get_experiment(&exp_id_typed)?
                && rec.status == ExperimentStatus::Running
                && let Some(pid) = rec.os_pid
            {
                return Ok(pid);
            }
        } else if status != "queued" {
            return Err(format!(
                "experiment {exp_id} transitioned unexpectedly to {status} before crash kill"
            )
            .into());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting for {exp_id} to become running with os_pid; last={status}"
            )
            .into());
        }
        std::thread::sleep(Duration::from_millis(30));
    }
}

fn find_metric_value(metrics: &[Value], name: &str) -> Result<f64, Box<dyn Error>> {
    metrics
        .iter()
        .find(|m| m["name"] == json!(name))
        .and_then(|m| m["value_f64"].as_f64())
        .ok_or_else(|| format!("missing metric '{name}' in {metrics:?}").into())
}

fn extract_chunk_tag(line: &str) -> Option<String> {
    line.split_whitespace()
        .find(|tok| tok.starts_with("chunk_"))
        .map(str::to_owned)
}

fn assert_compact_normal_metrics(metrics: &[Value]) -> Result<(), Box<dyn Error>> {
    assert!(!metrics.is_empty(), "expected at least one metric");
    for metric in metrics {
        let obj = metric
            .as_object()
            .ok_or_else(|| format!("expected metric object, got: {metric}"))?;
        assert!(
            !obj.contains_key("special_value"),
            "normal metric must omit special_value key: {metric}"
        );
        assert!(
            !obj.contains_key("is_anomaly"),
            "normal metric must omit is_anomaly key: {metric}"
        );
    }
    Ok(())
}

#[test]
fn repro_lifecycle_dual_process_cold_restart_orphan_recovery_and_retry_lineage()
-> Result<(), Box<dyn Error>> {
    let python = require_python_binary()?;
    let ws = TempWorkspace::new("cold_restart_orphan")?;
    let ws_path = ws.path().to_path_buf();
    let db_path = ws_path.join(".siftrun").join("state.sqlite3");
    let hold_flag = ws_path.join("hold_attempt1.flag");
    std::fs::write(&hold_flag, "hold\n")?;

    let script_path = ws_path.join("repro_cold_restart.py");
    std::fs::write(
        &script_path,
        concat!(
            "import os, sys, time\n",
            "if os.path.exists('hold_attempt1.flag'):\n",
            "    sys.stdout.write('attempt=1 phase=holding step=1 loss=0.950\\n')\n",
            "    sys.stdout.flush()\n",
            "    deadline = time.monotonic() + 30.0\n",
            "    while os.path.exists('hold_attempt1.flag') and time.monotonic() < deadline:\n",
            "        time.sleep(0.05)\n",
            "    sys.exit(0)\n",
            "sys.stdout.write('step=100 epoch=1 loss=0.312 acc=91.4%\\n')\n",
            "sys.stdout.write('REPRO_RETRY_SUCCESS\\n')\n",
            "sys.stdout.flush()\n",
        ),
    )?;

    let mut child_guard = OrphanChildCleanupGuard::new(hold_flag.clone());

    let mut client1 = McpStdioClient::spawn(ws.path())?;
    let _ = client1.initialize()?;

    let (submit_env, submit_err) = client1.call_tool(
        "exp_submit",
        json!({
            "name": "cold_restart_repro",
            "command": [python, "repro_cold_restart.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false
        }),
    )?;
    assert!(!submit_err, "exp_submit failed: {submit_env}");
    assert_eq!(submit_env["status"], json!("ok"));
    let exp1_id = submit_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp1_id")?
        .to_owned();

    let child_pid =
        wait_for_running_with_pid(&mut client1, &db_path, &exp1_id, RUNNING_WAIT_TIMEOUT)?;
    child_guard.set_pid(child_pid);

    let (p1_lines, p1_max_bytes) = client1.kill_abruptly_and_cleanup(&mut child_guard)?;
    assert!(p1_lines >= 2);
    assert!(p1_max_bytes > 0 && p1_max_bytes <= MAX_ENVELOPE_BYTES);

    {
        let store = SqliteExperimentStore::open(&db_path)?;
        let exp1_before_restart = store
            .get_experiment(&ExperimentId::new(&exp1_id)?)?
            .ok_or("missing exp1 in sqlite before restart")?;
        assert_eq!(exp1_before_restart.status, ExperimentStatus::Running);
    }

    let mut client2 = McpStdioClient::spawn(ws.path())?;
    let _ = client2.initialize()?;

    let (ws_after_boot, ws_after_boot_err) = client2.call_tool("workspace_status", json!({}))?;
    assert!(!ws_after_boot_err);
    assert_eq!(ws_after_boot["status"], json!("degraded"));
    assert_eq!(ws_after_boot["data"]["counts"]["orphaned"], json!(1));
    assert_eq!(ws_after_boot["data"]["counts"]["running"], json!(0));
    assert_eq!(ws_after_boot["data"]["counts"]["succeeded"], json!(0));

    let (status_exp1, status_exp1_err) = client2.call_tool(
        "exp_control",
        json!({
            "action": "status",
            "exp_id": exp1_id
        }),
    )?;
    assert!(!status_exp1_err);
    assert_eq!(status_exp1["data"]["current_status"], json!("orphaned"));

    let (retry_env, retry_err) = client2.call_tool(
        "exp_control",
        json!({
            "action": "retry",
            "exp_id": exp1_id
        }),
    )?;
    assert!(!retry_err, "exp_control(retry) failed: {retry_env}");
    assert_eq!(retry_env["data"]["action"], json!("retry"));
    assert_eq!(retry_env["data"]["exp_id"], json!(exp1_id));
    assert_eq!(retry_env["data"]["previous_status"], json!("orphaned"));
    let exp2_id = retry_env["data"]["new_exp_id"]
        .as_str()
        .ok_or("missing retry new_exp_id")?
        .to_owned();
    assert_ne!(exp2_id, exp1_id);

    let final_exp2 = wait_for_terminal_status(&mut client2, &exp2_id, EXPERIMENT_TIMEOUT)?;
    assert_eq!(final_exp2["data"]["current_status"], json!("succeeded"));
    assert_eq!(final_exp2["data"]["exit_code"], json!(0));

    let (metrics_env, metrics_err) = client2.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp2_id,
            "mode": "metrics",
            "metric_names": ["loss", "acc"]
        }),
    )?;
    assert!(!metrics_err);
    let metrics = metrics_env["data"]["metrics"]
        .as_array()
        .ok_or("missing retry metrics array")?;
    assert!((find_metric_value(metrics, "loss")? - 0.312).abs() <= 1e-6);
    assert!((find_metric_value(metrics, "acc")? - 91.4).abs() <= 1e-6);

    let (search_env, search_err) = client2.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp2_id,
            "mode": "search",
            "query": "REPRO_RETRY_SUCCESS"
        }),
    )?;
    assert!(!search_err);
    let search_lines = search_env["data"]["log_lines"]
        .as_array()
        .ok_or("missing search log_lines")?;
    assert!(search_lines.iter().any(|item| {
        item["text"]
            .as_str()
            .is_some_and(|t| t.contains("REPRO_RETRY_SUCCESS"))
    }));

    let (ws_final, ws_final_err) = client2.call_tool(
        "workspace_status",
        json!({
            "recent_limit": 10
        }),
    )?;
    assert!(!ws_final_err);
    assert_eq!(ws_final["status"], json!("degraded"));
    assert_eq!(ws_final["data"]["counts"]["orphaned"], json!(1));
    assert_eq!(ws_final["data"]["counts"]["succeeded"], json!(1));
    assert_eq!(ws_final["data"]["counts"]["running"], json!(0));
    let recent = ws_final["data"]["recent_experiments"]
        .as_array()
        .ok_or("missing recent_experiments")?;
    assert!(
        recent.iter().any(|item| {
            item["exp_id"] == json!(exp1_id) && item["status"] == json!("orphaned")
        })
    );
    assert!(
        recent.iter().any(|item| {
            item["exp_id"] == json!(exp2_id) && item["status"] == json!("succeeded")
        })
    );

    {
        let store = SqliteExperimentStore::open(&db_path)?;
        let exp1_typed = ExperimentId::new(&exp1_id)?;
        let exp2_typed = ExperimentId::new(&exp2_id)?;
        let exp1_rec = store
            .get_experiment(&exp1_typed)?
            .ok_or("missing exp1 record after retry")?;
        let exp2_rec = store
            .get_experiment(&exp2_typed)?
            .ok_or("missing exp2 record after retry")?;
        assert_eq!(exp1_rec.status, ExperimentStatus::Orphaned);
        assert_eq!(exp1_rec.attempt_number, 1);
        assert_eq!(exp1_rec.parent_exp_id, None);
        assert_eq!(exp1_rec.recovery_count, 1);

        assert_eq!(exp2_rec.status, ExperimentStatus::Succeeded);
        assert_eq!(exp2_rec.attempt_number, 2);
        assert_eq!(exp2_rec.parent_exp_id, Some(exp1_typed.clone()));
        assert_eq!(exp2_rec.exit_code, Some(0));

        let events = store.list_experiment_events(&exp1_typed)?;
        assert!(events.iter().any(|ev| {
            ev.from_status == Some(ExperimentStatus::Running)
                && ev.to_status == ExperimentStatus::Orphaned
                && ev.reason == "startup_orphan_recovery"
        }));
    }

    let (exit_status, stderr, p2_lines, p2_max_bytes) = client2.finish()?;
    assert!(
        exit_status.success(),
        "process 2 exited non-zero: {exit_status}"
    );
    assert!(
        stderr.contains("recovered 1 stale running experiment"),
        "expected startup orphan recovery log on stderr, got: {stderr}"
    );
    assert!(p2_lines >= 8);
    let max_bytes = p1_max_bytes.max(p2_max_bytes);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);
    eprintln!("repro_lifecycle_cold_restart_max_envelope_bytes={max_bytes}");

    drop(ws);
    assert!(
        !ws_path.exists(),
        "temp workspace leaked: {}",
        ws_path.display()
    );
    Ok(())
}

#[test]
fn repro_lifecycle_four_way_concurrent_isolation_and_cursor_pagination()
-> Result<(), Box<dyn Error>> {
    let python = require_python_binary()?;
    let ws = TempWorkspace::new("concurrent_4x_pagination")?;
    let ws_path = ws.path().to_path_buf();

    std::fs::write(
        ws_path.join("emit_paginated.py"),
        concat!(
            "import sys\n",
            "pad = (b'p' * 63 + b'\\r') * 1016\n",
            "for k in range(1, 13):\n",
            "    if k == 12:\n",
            "        head = f'PAGINATE_MARKER chunk_{k:02d} exp_alpha step=12 epoch=1 loss=0.125 acc=88.5% pad_'.encode('ascii')\n",
            "    else:\n",
            "        head = f'PAGINATE_MARKER chunk_{k:02d} exp_alpha pad_'.encode('ascii')\n",
            "    fill_len = 511 - len(head)\n",
            "    tail = head + (b'A' * fill_len) + b'\\n'\n",
            "    if len(pad) + len(tail) != 65536:\n",
            "        raise RuntimeError('unexpected frame length')\n",
            "    sys.stdout.buffer.write(pad + tail)\n",
            "    sys.stdout.buffer.flush()\n",
        ),
    )?;

    std::fs::write(
        ws_path.join("emit_worker.py"),
        concat!(
            "import sys, time\n",
            "label, token, loss, acc, delay = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])\n",
            "time.sleep(delay)\n",
            "sys.stdout.write(f'{token} start label={label}\\n')\n",
            "sys.stdout.write(f'step=50 epoch=1 loss={loss} acc={acc}%\\n')\n",
            "sys.stdout.write(f'{token} done label={label}\\n')\n",
            "sys.stdout.flush()\n",
        ),
    )?;

    let mut client = McpStdioClient::spawn(ws.path())?;
    let _ = client.initialize()?;

    let (alpha_sub, alpha_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "repro_concurrent_alpha",
            "command": [python.as_str(), "emit_paginated.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false
        }),
    )?;
    assert!(!alpha_err, "alpha submit failed: {alpha_sub}");
    let alpha_id = alpha_sub["data"]["exp_id"]
        .as_str()
        .ok_or("missing alpha_id")?
        .to_owned();

    let worker_specs = [
        (
            "repro_concurrent_beta",
            "ISOLATION_TOKEN_BETA_UNIQUE",
            "0.250",
            "84.0",
            "0.05",
            0.250_f64,
            84.0_f64,
        ),
        (
            "repro_concurrent_gamma",
            "ISOLATION_TOKEN_GAMMA_UNIQUE",
            "0.375",
            "79.5",
            "0.08",
            0.375_f64,
            79.5_f64,
        ),
        (
            "repro_concurrent_delta",
            "ISOLATION_TOKEN_DELTA_UNIQUE",
            "0.500",
            "75.0",
            "0.03",
            0.500_f64,
            75.0_f64,
        ),
    ];

    let mut worker_ids = Vec::with_capacity(worker_specs.len());
    for (name, token, loss_s, acc_s, delay_s, _, _) in worker_specs {
        let (sub_env, sub_err) = client.call_tool(
            "exp_submit",
            json!({
                "name": name,
                "command": [python.as_str(), "emit_worker.py", name, token, loss_s, acc_s, delay_s],
                "target": { "kind": "local" },
                "timeout_secs": 30,
                "run_audit": false
            }),
        )?;
        assert!(!sub_err, "concurrent submit {name} failed: {sub_env}");
        let exp_id = sub_env["data"]["exp_id"]
            .as_str()
            .ok_or("missing worker exp_id")?
            .to_owned();
        worker_ids.push(exp_id);
    }

    let mut all_ids = vec![alpha_id.clone()];
    all_ids.extend(worker_ids.iter().cloned());
    let unique_ids: BTreeSet<&str> = all_ids.iter().map(String::as_str).collect();
    assert_eq!(unique_ids.len(), 4);

    for exp_id in &all_ids {
        let final_env = wait_for_terminal_status(&mut client, exp_id, EXPERIMENT_TIMEOUT)?;
        assert_eq!(final_env["data"]["current_status"], json!("succeeded"));
        assert_eq!(final_env["data"]["exit_code"], json!(0));
    }

    let (ws_env, ws_err) = client.call_tool(
        "workspace_status",
        json!({
            "recent_limit": 10
        }),
    )?;
    assert!(!ws_err);
    assert_eq!(ws_env["status"], json!("ok"));
    assert_eq!(ws_env["data"]["counts"]["succeeded"], json!(4));
    assert_eq!(ws_env["data"]["counts"]["running"], json!(0));
    assert_eq!(ws_env["data"]["counts"]["failed"], json!(0));
    assert_eq!(ws_env["data"]["counts"]["orphaned"], json!(0));
    let recent = ws_env["data"]["recent_experiments"]
        .as_array()
        .ok_or("missing recent_experiments")?;
    for exp_id in &all_ids {
        assert!(recent.iter().any(|item| item["exp_id"] == json!(exp_id)));
    }

    let (alpha_metrics_env, alpha_metrics_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": alpha_id,
            "mode": "metrics",
            "metric_names": ["loss", "acc"]
        }),
    )?;
    assert!(!alpha_metrics_err);
    let alpha_metrics = alpha_metrics_env["data"]["metrics"]
        .as_array()
        .ok_or("missing alpha metrics")?;
    assert!((find_metric_value(alpha_metrics, "loss")? - 0.125).abs() <= 1e-6);
    assert!((find_metric_value(alpha_metrics, "acc")? - 88.5).abs() <= 1e-6);

    let (alpha_cross, alpha_cross_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": alpha_id,
            "mode": "search",
            "query": "ISOLATION_TOKEN_BETA_UNIQUE"
        }),
    )?;
    assert!(!alpha_cross_err);
    assert!(
        alpha_cross["data"]["log_lines"]
            .as_array()
            .ok_or("missing alpha cross search lines")?
            .is_empty(),
        "cross-experiment log leak detected for alpha: {alpha_cross}"
    );

    for (idx, (_, token, _, _, _, expected_loss, expected_acc)) in worker_specs.iter().enumerate() {
        let exp_id = &worker_ids[idx];
        let (m_env, m_err) = client.call_tool(
            "log_and_metrics",
            json!({
                "exp_id": exp_id,
                "mode": "metrics",
                "metric_names": ["loss", "acc"]
            }),
        )?;
        assert!(!m_err);
        let metrics = m_env["data"]["metrics"]
            .as_array()
            .ok_or("missing worker metrics")?;
        assert!((find_metric_value(metrics, "loss")? - expected_loss).abs() <= 1e-6);
        assert!((find_metric_value(metrics, "acc")? - expected_acc).abs() <= 1e-6);

        let (own_search, own_err) = client.call_tool(
            "log_and_metrics",
            json!({
                "exp_id": exp_id,
                "mode": "search",
                "query": token
            }),
        )?;
        assert!(!own_err);
        let own_lines = own_search["data"]["log_lines"]
            .as_array()
            .ok_or("missing own search lines")?;
        assert!(
            own_lines
                .iter()
                .any(|line| { line["text"].as_str().is_some_and(|t| t.contains(token)) })
        );

        let other_token = worker_specs[(idx + 1) % worker_specs.len()].1;
        let (cross_search, cross_err) = client.call_tool(
            "log_and_metrics",
            json!({
                "exp_id": exp_id,
                "mode": "search",
                "query": other_token
            }),
        )?;
        assert!(!cross_err);
        let cross_lines = cross_search["data"]["log_lines"]
            .as_array()
            .ok_or("missing cross search lines")?;
        assert!(
            cross_lines.is_empty(),
            "cross-experiment log leak detected for {exp_id}: {cross_search}"
        );
    }

    let expected_tags: Vec<String> = (1..=PAGINATED_CHUNK_COUNT)
        .map(|k| format!("chunk_{k:02}"))
        .collect();

    let mut tail_seen_seqs = Vec::new();
    let mut tail_seen_tags = Vec::new();
    let mut tail_cursor: Option<String> = None;
    let mut tail_pages = 0usize;
    let mut tail_saw_truncation = false;
    loop {
        tail_pages += 1;
        assert!(tail_pages <= 10, "tail cursor pagination did not terminate");
        let args = match tail_cursor.as_deref() {
            Some(c) => json!({
                "exp_id": alpha_id,
                "mode": "tail",
                "cursor": c,
                "limit": 100
            }),
            None => json!({
                "exp_id": alpha_id,
                "mode": "tail",
                "limit": 100
            }),
        };
        let (page_env, page_err) = client.call_tool("log_and_metrics", args)?;
        assert!(!page_err, "tail page failed: {page_env}");
        let lines = page_env["data"]["log_lines"]
            .as_array()
            .ok_or("missing tail page log_lines")?;
        assert!(!lines.is_empty());
        for line in lines {
            let seq = line["seq"].as_u64().ok_or("missing line seq")?;
            let text = line["text"].as_str().ok_or("missing line text")?;
            if let Some(&prev) = tail_seen_seqs.last() {
                assert!(
                    seq > prev,
                    "tail seq must strictly increase: {prev} -> {seq}"
                );
            }
            tail_seen_seqs.push(seq);
            let tag = extract_chunk_tag(text)
                .ok_or_else(|| format!("missing chunk tag in tail line: {text}"))?;
            tail_seen_tags.push(tag);
        }
        let truncated = page_env["truncated"].as_bool().unwrap_or(false);
        if truncated {
            tail_saw_truncation = true;
            assert!(
                page_env["truncation_meta"]["total_bytes"]
                    .as_u64()
                    .unwrap_or(0)
                    > MAX_ENVELOPE_BYTES as u64
            );
            assert!(
                page_env["truncation_meta"]["omitted_items"]
                    .as_u64()
                    .unwrap_or(0)
                    > 0
            );
            assert!(page_env["truncation_meta"]["artifact_ref"].is_string());
            let next_cur = page_env["truncation_meta"]["next_cursor"]
                .as_str()
                .ok_or("truncated tail response missing next_cursor")?
                .to_owned();
            tail_cursor = Some(next_cur);
        } else {
            break;
        }
    }
    assert!(
        tail_saw_truncation,
        "expected tail pagination to hit 4096B truncation"
    );
    assert!(tail_pages >= 2);
    assert_eq!(tail_seen_tags, expected_tags);

    let last_seq = *tail_seen_seqs.last().ok_or("missing last tail seq")?;
    let (tail_end_env, tail_end_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": alpha_id,
            "mode": "tail",
            "cursor": encode_seq_cursor(last_seq),
            "limit": 10
        }),
    )?;
    assert!(!tail_end_err);
    assert!(
        tail_end_env["data"]["log_lines"]
            .as_array()
            .ok_or("missing tail end log_lines")?
            .is_empty()
    );

    let (tail_last3_env, tail_last3_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": alpha_id,
            "mode": "tail",
            "limit": 3
        }),
    )?;
    assert!(!tail_last3_err);
    let tail_last3_tags: Vec<String> = tail_last3_env["data"]["log_lines"]
        .as_array()
        .ok_or("missing tail_last3 log_lines")?
        .iter()
        .filter_map(|line| line["text"].as_str().and_then(extract_chunk_tag))
        .collect();
    assert_eq!(
        tail_last3_tags,
        vec![
            "chunk_10".to_owned(),
            "chunk_11".to_owned(),
            "chunk_12".to_owned()
        ]
    );

    let mut search_limit_seqs = Vec::new();
    let mut search_limit_tags = Vec::new();
    let mut search_cursor: Option<String> = None;
    let mut search_limit_pages = 0usize;
    loop {
        let args = match search_cursor.as_deref() {
            Some(c) => json!({
                "exp_id": alpha_id,
                "mode": "search",
                "query": "PAGINATE_MARKER",
                "cursor": c,
                "limit": 3
            }),
            None => json!({
                "exp_id": alpha_id,
                "mode": "search",
                "query": "PAGINATE_MARKER",
                "limit": 3
            }),
        };
        let (page_env, page_err) = client.call_tool("log_and_metrics", args)?;
        assert!(!page_err, "search limit page failed: {page_env}");
        assert_eq!(page_env["truncated"], json!(false));
        let lines = page_env["data"]["log_lines"]
            .as_array()
            .ok_or("missing search page log_lines")?;
        if lines.is_empty() {
            break;
        }
        search_limit_pages += 1;
        assert!(search_limit_pages <= 10);
        assert!(lines.len() <= 3);
        let mut page_last_seq = 0u64;
        for line in lines {
            let seq = line["seq"].as_u64().ok_or("missing search line seq")?;
            let text = line["text"].as_str().ok_or("missing search line text")?;
            if let Some(&prev) = search_limit_seqs.last() {
                assert!(
                    seq > prev,
                    "search seq must strictly increase: {prev} -> {seq}"
                );
            }
            search_limit_seqs.push(seq);
            page_last_seq = seq;
            let tag = extract_chunk_tag(text)
                .ok_or_else(|| format!("missing chunk tag in search line: {text}"))?;
            search_limit_tags.push(tag);
        }
        search_cursor = Some(encode_seq_cursor(page_last_seq));
    }
    assert_eq!(search_limit_pages, 4);
    assert_eq!(search_limit_tags, expected_tags);

    let mut search_trunc_seqs = Vec::new();
    let mut search_trunc_tags = Vec::new();
    let mut search_trunc_cursor: Option<String> = None;
    let mut search_saw_truncation = false;
    let mut search_trunc_pages = 0usize;
    loop {
        search_trunc_pages += 1;
        assert!(search_trunc_pages <= 10);
        let args = match search_trunc_cursor.as_deref() {
            Some(c) => json!({
                "exp_id": alpha_id,
                "mode": "search",
                "query": "PAGINATE_MARKER",
                "cursor": c,
                "limit": 100
            }),
            None => json!({
                "exp_id": alpha_id,
                "mode": "search",
                "query": "PAGINATE_MARKER",
                "limit": 100
            }),
        };
        let (page_env, page_err) = client.call_tool("log_and_metrics", args)?;
        assert!(!page_err, "search trunc page failed: {page_env}");
        let lines = page_env["data"]["log_lines"]
            .as_array()
            .ok_or("missing search trunc log_lines")?;
        assert!(!lines.is_empty());
        for line in lines {
            let seq = line["seq"].as_u64().ok_or("missing search trunc seq")?;
            let text = line["text"].as_str().ok_or("missing search trunc text")?;
            if let Some(&prev) = search_trunc_seqs.last() {
                assert!(seq > prev);
            }
            search_trunc_seqs.push(seq);
            let tag = extract_chunk_tag(text)
                .ok_or_else(|| format!("missing chunk tag in search trunc line: {text}"))?;
            search_trunc_tags.push(tag);
        }
        if page_env["truncated"].as_bool().unwrap_or(false) {
            search_saw_truncation = true;
            let next_cur = page_env["truncation_meta"]["next_cursor"]
                .as_str()
                .ok_or("truncated search response missing next_cursor")?
                .to_owned();
            search_trunc_cursor = Some(next_cur);
        } else {
            break;
        }
    }
    assert!(search_saw_truncation);
    assert_eq!(search_trunc_tags, expected_tags);

    let (bad_cursor_env, bad_cursor_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": alpha_id,
            "mode": "tail",
            "cursor": "invalid_cursor",
            "limit": 5
        }),
    )?;
    assert!(bad_cursor_err);
    assert_eq!(bad_cursor_env["status"], json!("error"));
    assert_eq!(bad_cursor_env["error"]["code"], json!("INVALID_INPUT"));

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(
        exit_status.success(),
        "server exited non-zero: {exit_status}"
    );
    assert!(line_count >= 25);
    assert!(max_bytes > 3000 && max_bytes <= MAX_ENVELOPE_BYTES);
    eprintln!("repro_lifecycle_concurrent_pagination_max_envelope_bytes={max_bytes}");

    drop(ws);
    assert!(
        !ws_path.exists(),
        "temp workspace leaked: {}",
        ws_path.display()
    );
    Ok(())
}

#[test]
fn repro_lifecycle_idempotency_oom_summary_and_retry_success() -> Result<(), Box<dyn Error>> {
    let python = require_python_binary()?;
    let ws = TempWorkspace::new("idem_oom_retry")?;
    let ws_path = ws.path().to_path_buf();
    let db_path = ws_path.join(".siftrun").join("state.sqlite3");
    let config_path = ws_path.join("batch_config.txt");
    let exec_count_path = ws_path.join("exec_count.txt");
    std::fs::write(&config_path, "batch_size=256\n")?;

    std::fs::write(
        ws_path.join("repro_oom_train.py"),
        concat!(
            "import sys\n",
            "with open('exec_count.txt', 'a', encoding='utf-8') as f:\n",
            "    f.write('run\\n')\n",
            "with open('batch_config.txt', 'r', encoding='utf-8') as f:\n",
            "    cfg = f.read().strip()\n",
            "for i in range(120):\n",
            "    sys.stdout.write(f'2026-12-30 12:00:00 INFO dataloader batch {i}/120 ready\\n')\n",
            "if 'batch_size=256' in cfg:\n",
            "    sys.stdout.write('step=10 epoch=1 loss=1.420\\n')\n",
            "    sys.stdout.flush()\n",
            "    sys.stderr.write('Traceback (most recent call last):\\n')\n",
            "    sys.stderr.write('  File \"repro_oom_train.py\", line 42, in train_step\\n')\n",
            "    sys.stderr.write('    loss.backward()\\n')\n",
            "    sys.stderr.write('torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB (batch_size=256)\\n')\n",
            "    sys.stderr.flush()\n",
            "    sys.exit(1)\n",
            "sys.stdout.write('step=50 epoch=1 loss=0.285 acc=93.2%\\n')\n",
            "sys.stdout.write('REPRO_OOM_FIXED_SUCCESS\\n')\n",
            "sys.stdout.flush()\n",
        ),
    )?;

    let mut client = McpStdioClient::spawn(ws.path())?;
    let _ = client.initialize()?;

    let idem_key = "repro_idem_oom_v1";
    let (submit1, submit1_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "repro_oom_diag_loop",
            "command": [python.as_str(), "repro_oom_train.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "idempotency_key": idem_key
        }),
    )?;
    assert!(!submit1_err, "first submit failed: {submit1}");
    assert_eq!(submit1["status"], json!("ok"));
    assert_eq!(submit1["data"]["deduplicated"], json!(false));
    let exp1_id = submit1["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp1_id")?
        .to_owned();

    let failed_status = wait_for_terminal_status(&mut client, &exp1_id, EXPERIMENT_TIMEOUT)?;
    assert_eq!(failed_status["data"]["current_status"], json!("failed"));
    assert_eq!(failed_status["data"]["exit_code"], json!(1));
    assert_eq!(
        std::fs::read_to_string(&exec_count_path)?.lines().count(),
        1
    );

    let (dup_submit, dup_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "repro_oom_diag_loop",
            "command": [python.as_str(), "repro_oom_train.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "idempotency_key": idem_key
        }),
    )?;
    assert!(!dup_err, "dedup submit failed: {dup_submit}");
    assert_eq!(dup_submit["data"]["exp_id"], json!(exp1_id));
    assert_eq!(dup_submit["data"]["deduplicated"], json!(true));
    assert_eq!(dup_submit["data"]["status"], json!("failed"));
    assert_eq!(
        std::fs::read_to_string(&exec_count_path)?.lines().count(),
        1
    );

    let (ws_mid, ws_mid_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!ws_mid_err);
    assert_eq!(ws_mid["data"]["counts"]["failed"], json!(1));
    assert_eq!(ws_mid["data"]["counts"]["succeeded"], json!(0));
    assert_eq!(ws_mid["data"]["counts"]["running"], json!(0));

    let (summary1, summary1_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp1_id,
            "mode": "summary",
            "limit": 20
        }),
    )?;
    assert!(!summary1_err, "summary query failed: {summary1}");
    assert_eq!(summary1["status"], json!("ok"));
    assert_eq!(
        summary1["data"]["compression"]["has_fatal_trace"],
        json!(true)
    );
    assert!(
        summary1["data"]["compression"]["raw_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );
    assert!(summary1["data"]["artifact_ref"].is_string());

    let summary1_lines = summary1["data"]["log_lines"]
        .as_array()
        .ok_or("missing summary1 log_lines")?;
    assert!(
        summary1_lines.iter().any(|line| {
            line["text"].as_str().is_some_and(|t| {
                t.contains("torch.cuda.OutOfMemoryError") && t.contains("CUDA out of memory")
            })
        }),
        "expected fatal OOM error in summary1: {summary1}"
    );
    let summary1_metrics = summary1["data"]["metrics"]
        .as_array()
        .ok_or("missing summary1 metrics")?;
    assert!((find_metric_value(summary1_metrics, "loss")? - 1.420).abs() <= 1e-6);

    std::fs::write(&config_path, "batch_size=64\n")?;

    let (retry_env, retry_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "retry",
            "exp_id": exp1_id
        }),
    )?;
    assert!(!retry_err, "retry after OOM failed: {retry_env}");
    assert_eq!(retry_env["data"]["action"], json!("retry"));
    assert_eq!(retry_env["data"]["exp_id"], json!(exp1_id));
    assert_eq!(retry_env["data"]["previous_status"], json!("failed"));
    let exp2_id = retry_env["data"]["new_exp_id"]
        .as_str()
        .ok_or("missing exp2_id on retry")?
        .to_owned();
    assert_ne!(exp2_id, exp1_id);

    let ok_status = wait_for_terminal_status(&mut client, &exp2_id, EXPERIMENT_TIMEOUT)?;
    assert_eq!(ok_status["data"]["current_status"], json!("succeeded"));
    assert_eq!(ok_status["data"]["exit_code"], json!(0));
    assert_eq!(
        std::fs::read_to_string(&exec_count_path)?.lines().count(),
        2
    );

    let (summary2, summary2_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp2_id,
            "mode": "summary",
            "limit": 20
        }),
    )?;
    assert!(!summary2_err);
    assert_eq!(summary2["status"], json!("ok"));
    assert_eq!(
        summary2["data"]["compression"]["has_fatal_trace"],
        json!(false)
    );

    let (metrics2_env, metrics2_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp2_id,
            "mode": "metrics",
            "metric_names": ["loss", "acc"]
        }),
    )?;
    assert!(!metrics2_err);
    let metrics2 = metrics2_env["data"]["metrics"]
        .as_array()
        .ok_or("missing metrics2 array")?;
    assert!((find_metric_value(metrics2, "loss")? - 0.285).abs() <= 1e-6);
    assert!((find_metric_value(metrics2, "acc")? - 93.2).abs() <= 1e-6);

    let (search2_env, search2_err) = client.call_tool(
        "log_and_metrics",
        json!({
            "exp_id": exp2_id,
            "mode": "search",
            "query": "REPRO_OOM_FIXED_SUCCESS"
        }),
    )?;
    assert!(!search2_err);
    let search2_lines = search2_env["data"]["log_lines"]
        .as_array()
        .ok_or("missing search2 log_lines")?;
    assert!(search2_lines.iter().any(|line| {
        line["text"]
            .as_str()
            .is_some_and(|t| t.contains("REPRO_OOM_FIXED_SUCCESS"))
    }));

    let (dup3_env, dup3_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "repro_oom_diag_loop",
            "command": [python.as_str(), "repro_oom_train.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "idempotency_key": idem_key
        }),
    )?;
    assert!(!dup3_err);
    assert_eq!(dup3_env["data"]["exp_id"], json!(exp1_id));
    assert_eq!(dup3_env["data"]["deduplicated"], json!(true));
    assert_eq!(
        std::fs::read_to_string(&exec_count_path)?.lines().count(),
        2
    );

    let (ws_final, ws_final_err) = client.call_tool(
        "workspace_status",
        json!({
            "recent_limit": 10
        }),
    )?;
    assert!(!ws_final_err);
    assert_eq!(ws_final["status"], json!("ok"));
    assert_eq!(ws_final["data"]["counts"]["failed"], json!(1));
    assert_eq!(ws_final["data"]["counts"]["succeeded"], json!(1));
    assert_eq!(ws_final["data"]["counts"]["running"], json!(0));
    assert_eq!(ws_final["data"]["counts"]["orphaned"], json!(0));
    let recent = ws_final["data"]["recent_experiments"]
        .as_array()
        .ok_or("missing final recent_experiments")?;
    assert!(
        recent
            .iter()
            .any(|item| { item["exp_id"] == json!(exp1_id) && item["status"] == json!("failed") })
    );
    assert!(
        recent.iter().any(|item| {
            item["exp_id"] == json!(exp2_id) && item["status"] == json!("succeeded")
        })
    );

    {
        let store = SqliteExperimentStore::open(&db_path)?;
        let exp1_typed = ExperimentId::new(&exp1_id)?;
        let exp2_typed = ExperimentId::new(&exp2_id)?;
        let exp1_rec = store
            .get_experiment(&exp1_typed)?
            .ok_or("missing exp1 in sqlite")?;
        let exp2_rec = store
            .get_experiment(&exp2_typed)?
            .ok_or("missing exp2 in sqlite")?;
        assert_eq!(exp1_rec.status, ExperimentStatus::Failed);
        assert_eq!(exp1_rec.exit_code, Some(1));
        assert_eq!(exp1_rec.attempt_number, 1);
        assert_eq!(exp1_rec.parent_exp_id, None);
        assert_eq!(exp1_rec.idempotency_key.as_deref(), Some(idem_key));

        assert_eq!(exp2_rec.status, ExperimentStatus::Succeeded);
        assert_eq!(exp2_rec.exit_code, Some(0));
        assert_eq!(exp2_rec.attempt_number, 2);
        assert_eq!(exp2_rec.parent_exp_id, Some(exp1_typed));
        assert_eq!(exp2_rec.idempotency_key, None);
    }

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(
        exit_status.success(),
        "server exited non-zero: {exit_status}"
    );
    assert!(line_count >= 12);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);
    eprintln!("repro_lifecycle_idem_oom_retry_max_envelope_bytes={max_bytes}");

    drop(ws);
    assert!(
        !ws_path.exists(),
        "temp workspace leaked: {}",
        ws_path.display()
    );
    Ok(())
}

#[test]
fn repro_lifecycle_zero_polling_compact_json_and_wait_bounds() -> Result<(), Box<dyn Error>> {
    let python = require_python_binary()?;
    let ws = TempWorkspace::new("zero_polling_e2e")?;
    let ws_path = ws.path().to_path_buf();
    let db_path = ws_path.join(".siftrun").join("state.sqlite3");
    let fix_flag = ws_path.join("fix_mode.flag");
    let train_exec_count_path = ws_path.join("train_exec_count.txt");
    let slow_exec_count_path = ws_path.join("slow_exec_count.txt");
    let guard_sentinel_path = ws_path.join("invalid_wait_should_not_exist.flag");

    std::fs::write(&fix_flag, "buggy\n")?;
    std::fs::write(
        ws_path.join("train.py"),
        concat!(
            "import sys\n",
            "with open('train_exec_count.txt', 'a', encoding='utf-8') as f:\n",
            "    f.write('run\\n')\n",
            "with open('fix_mode.flag', 'r', encoding='utf-8') as f:\n",
            "    mode = f.read().strip()\n",
            "if mode != 'fixed':\n",
            "    sys.stdout.write('step=1 epoch=1 loss=2.340\\n')\n",
            "    sys.stdout.flush()\n",
            "    sys.stderr.write('Traceback (most recent call last):\\n')\n",
            "    sys.stderr.write('  File \"train.py\", line 87, in run_epoch\\n')\n",
            "    sys.stderr.write('    logits = model(batch)\\n')\n",
            "    for idx in range(1, 17):\n",
            "        sys.stderr.write(f'  File \"/opt/venv/lib/python3.11/site-packages/torch/nn/layer_{idx:02d}.py\", line {100 + idx}, in forward_{idx:02d}\\n')\n",
            "        sys.stderr.write(f'    return self.block_{idx:02d}(x)\\n')\n",
            "    sys.stderr.write('RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x768 and 512x1024)\\n')\n",
            "    sys.stderr.flush()\n",
            "    sys.exit(1)\n",
            "sys.stdout.write('step=100 epoch=1 loss=0.142 acc=0.935\\n')\n",
            "sys.stdout.write('ZERO_POLL_RETRY_CONVERGED\\n')\n",
            "sys.stdout.flush()\n",
        ),
    )?;

    std::fs::write(
        ws_path.join("slow_train.py"),
        concat!(
            "import sys, time\n",
            "with open('slow_exec_count.txt', 'a', encoding='utf-8') as f:\n",
            "    f.write('run\\n')\n",
            "sys.stdout.write('step=10 epoch=1 loss=0.610\\n')\n",
            "sys.stdout.flush()\n",
            "time.sleep(1.9)\n",
            "sys.stdout.write('step=200 epoch=2 loss=0.088 acc=0.964\\n')\n",
            "sys.stdout.write('SLOW_RUN_CONVERGED\\n')\n",
            "sys.stdout.flush()\n",
        ),
    )?;

    let mut client = McpStdioClient::spawn(ws.path())?;
    let _ = client.initialize()?;

    let (turn1_env, turn1_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "zero_poll_crash_retry",
            "command": [python.as_str(), "train.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "wait_secs": 15
        }),
    )?;
    assert!(!turn1_err, "turn 1 exp_submit failed: {turn1_env}");
    assert!(
        client.last_raw_stdout_len() <= MAX_ENVELOPE_BYTES,
        "turn 1 JSON-RPC response exceeded {MAX_ENVELOPE_BYTES} bytes: {}",
        client.last_raw_stdout_len()
    );
    assert_eq!(turn1_env["status"], json!("ok"));
    assert_eq!(turn1_env["data"]["status"], json!("failed"));
    assert_eq!(turn1_env["data"]["exit_code"], json!(1));
    assert_eq!(turn1_env["data"]["deduplicated"], json!(false));
    let exp1_id = turn1_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp1_id")?
        .to_owned();
    let turn1_summary = turn1_env["data"]["summary"]
        .as_object()
        .ok_or("turn 1 response missing inline summary")?;
    let turn1_lines = turn1_summary
        .get("log_lines")
        .and_then(Value::as_array)
        .ok_or("turn 1 summary missing log_lines")?;
    assert!(
        turn1_lines.iter().any(|line| {
            line["text"]
                .as_str()
                .is_some_and(|t| t.contains("train.py") && t.contains("run_epoch"))
        }),
        "turn 1 inline summary missing user frame train.py: {turn1_env}"
    );
    assert!(
        turn1_lines.iter().any(|line| {
            line["text"].as_str().is_some_and(|t| {
                t.contains("RuntimeError")
                    && t.contains("mat1 and mat2 shapes cannot be multiplied")
            })
        }),
        "turn 1 inline summary missing root RuntimeError: {turn1_env}"
    );
    assert!(
        turn1_lines.iter().any(|line| {
            line["text"]
                .as_str()
                .is_some_and(|t| t.contains("library frames omitted"))
        }),
        "turn 1 inline summary expected distilled library-frame omission marker: {turn1_env}"
    );
    assert_eq!(
        std::fs::read_to_string(&train_exec_count_path)?
            .lines()
            .count(),
        1
    );

    std::fs::write(&fix_flag, "fixed\n")?;

    let (turn2_env, turn2_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "retry",
            "exp_id": exp1_id,
            "wait_secs": 15
        }),
    )?;
    assert!(!turn2_err, "turn 2 exp_control(retry) failed: {turn2_env}");
    assert!(
        client.last_raw_stdout_len() <= MAX_ENVELOPE_BYTES,
        "turn 2 JSON-RPC response exceeded {MAX_ENVELOPE_BYTES} bytes: {}",
        client.last_raw_stdout_len()
    );
    assert_eq!(turn2_env["status"], json!("ok"));
    assert_eq!(turn2_env["data"]["action"], json!("retry"));
    assert_eq!(turn2_env["data"]["exp_id"], json!(exp1_id));
    assert_eq!(turn2_env["data"]["previous_status"], json!("failed"));
    assert_eq!(turn2_env["data"]["current_status"], json!("succeeded"));
    assert_eq!(turn2_env["data"]["exit_code"], json!(0));
    let exp2_id = turn2_env["data"]["new_exp_id"]
        .as_str()
        .ok_or("missing exp2_id on turn 2 retry")?
        .to_owned();
    assert_ne!(exp2_id, exp1_id);
    let turn2_summary = turn2_env["data"]["summary"]
        .as_object()
        .ok_or("turn 2 retry response missing inline summary")?;
    let turn2_metrics = turn2_summary
        .get("metrics")
        .and_then(Value::as_array)
        .ok_or("turn 2 summary missing metrics")?;
    assert_compact_normal_metrics(turn2_metrics)?;
    assert!((find_metric_value(turn2_metrics, "loss")? - 0.142).abs() <= 1e-6);
    assert!((find_metric_value(turn2_metrics, "acc")? - 0.935).abs() <= 1e-6);
    assert_eq!(
        std::fs::read_to_string(&train_exec_count_path)?
            .lines()
            .count(),
        2
    );
    assert_eq!(client.status_poll_calls(), 0);

    let slow_idem_key = "zero_poll_slow_idem_v1";
    let (slow_sub_env, slow_sub_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "zero_poll_slow_run",
            "command": [python.as_str(), "slow_train.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "idempotency_key": slow_idem_key,
            "wait_secs": 1
        }),
    )?;
    assert!(!slow_sub_err, "slow exp_submit failed: {slow_sub_env}");
    assert_eq!(slow_sub_env["status"], json!("ok"));
    let slow_data = slow_sub_env["data"]
        .as_object()
        .ok_or("slow exp_submit data must be object")?;
    assert_eq!(slow_data.get("status"), Some(&json!("running")));
    assert_eq!(slow_data.get("deduplicated"), Some(&json!(false)));
    assert!(
        !slow_data.contains_key("summary"),
        "running exp_submit must omit summary key: {slow_sub_env}"
    );
    assert!(
        !slow_data.contains_key("exit_code"),
        "running exp_submit must omit exit_code key: {slow_sub_env}"
    );
    let slow_exp_id = slow_data
        .get("exp_id")
        .and_then(Value::as_str)
        .ok_or("missing slow_exp_id")?
        .to_owned();

    let (long_poll_env, long_poll_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "status",
            "exp_id": slow_exp_id,
            "wait_secs": 5
        }),
    )?;
    assert!(
        !long_poll_err,
        "long-poll exp_control(status) failed: {long_poll_env}"
    );
    assert!(
        client.last_raw_stdout_len() <= MAX_ENVELOPE_BYTES,
        "long-poll JSON-RPC response exceeded {MAX_ENVELOPE_BYTES} bytes: {}",
        client.last_raw_stdout_len()
    );
    assert_eq!(long_poll_env["status"], json!("ok"));
    assert_eq!(long_poll_env["data"]["current_status"], json!("succeeded"));
    assert_eq!(long_poll_env["data"]["exit_code"], json!(0));
    let long_poll_summary = long_poll_env["data"]["summary"]
        .as_object()
        .ok_or("long-poll status missing inline summary")?;
    let long_poll_metrics = long_poll_summary
        .get("metrics")
        .and_then(Value::as_array)
        .ok_or("long-poll summary missing metrics")?;
    assert_compact_normal_metrics(long_poll_metrics)?;
    assert!((find_metric_value(long_poll_metrics, "loss")? - 0.088).abs() <= 1e-6);
    assert!((find_metric_value(long_poll_metrics, "acc")? - 0.964).abs() <= 1e-6);
    assert_eq!(client.status_poll_calls(), 1);
    assert_eq!(
        std::fs::read_to_string(&slow_exec_count_path)?
            .lines()
            .count(),
        1
    );

    let (dedup_env, dedup_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "zero_poll_slow_run",
            "command": [python.as_str(), "slow_train.py"],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "idempotency_key": slow_idem_key,
            "wait_secs": 5
        }),
    )?;
    assert!(!dedup_err, "dedup exp_submit failed: {dedup_env}");
    assert!(
        client.last_raw_stdout_len() <= MAX_ENVELOPE_BYTES,
        "dedup JSON-RPC response exceeded {MAX_ENVELOPE_BYTES} bytes: {}",
        client.last_raw_stdout_len()
    );
    assert_eq!(dedup_env["status"], json!("ok"));
    assert_eq!(dedup_env["data"]["exp_id"], json!(slow_exp_id));
    assert_eq!(dedup_env["data"]["deduplicated"], json!(true));
    assert_eq!(dedup_env["data"]["status"], json!("succeeded"));
    assert_eq!(dedup_env["data"]["exit_code"], json!(0));
    let dedup_summary = dedup_env["data"]["summary"]
        .as_object()
        .ok_or("dedup exp_submit missing inline summary")?;
    let dedup_metrics = dedup_summary
        .get("metrics")
        .and_then(Value::as_array)
        .ok_or("dedup summary missing metrics")?;
    assert_compact_normal_metrics(dedup_metrics)?;
    assert!((find_metric_value(dedup_metrics, "loss")? - 0.088).abs() <= 1e-6);
    assert!((find_metric_value(dedup_metrics, "acc")? - 0.964).abs() <= 1e-6);
    assert_eq!(
        std::fs::read_to_string(&slow_exec_count_path)?
            .lines()
            .count(),
        1
    );

    let (ws_before_invalid, ws_before_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!ws_before_err);
    assert_eq!(ws_before_invalid["data"]["counts"]["failed"], json!(1));
    assert_eq!(ws_before_invalid["data"]["counts"]["succeeded"], json!(2));
    assert_eq!(ws_before_invalid["data"]["counts"]["running"], json!(0));
    assert_eq!(ws_before_invalid["data"]["counts"]["queued"], json!(0));
    assert_eq!(ws_before_invalid["data"]["counts"]["orphaned"], json!(0));

    let (bad_submit_env, bad_submit_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "zero_poll_invalid_wait",
            "command": [
                python.as_str(),
                "-c",
                "open('invalid_wait_should_not_exist.flag', 'w').write('mutated')"
            ],
            "target": { "kind": "local" },
            "timeout_secs": 30,
            "run_audit": false,
            "wait_secs": 61
        }),
    )?;
    assert!(
        bad_submit_err,
        "exp_submit(wait_secs=61) must return isError=true: {bad_submit_env}"
    );
    assert_eq!(bad_submit_env["status"], json!("error"));
    assert_eq!(bad_submit_env["error"]["code"], json!("INVALID_INPUT"));

    let (bad_control_env, bad_control_err) = client.call_tool(
        "exp_control",
        json!({
            "action": "status",
            "exp_id": slow_exp_id,
            "wait_secs": 61
        }),
    )?;
    assert!(
        bad_control_err,
        "exp_control(wait_secs=61) must return isError=true: {bad_control_env}"
    );
    assert_eq!(bad_control_env["status"], json!("error"));
    assert_eq!(bad_control_env["error"]["code"], json!("INVALID_INPUT"));

    assert!(
        !guard_sentinel_path.exists(),
        "invalid exp_submit(wait_secs=61) unexpectedly executed command"
    );

    let (ws_after_invalid, ws_after_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!ws_after_err);
    assert_eq!(
        ws_after_invalid["data"]["counts"],
        ws_before_invalid["data"]["counts"]
    );

    {
        let store = SqliteExperimentStore::open(&db_path)?;
        let exp1_typed = ExperimentId::new(&exp1_id)?;
        let exp2_typed = ExperimentId::new(&exp2_id)?;
        let slow_typed = ExperimentId::new(&slow_exp_id)?;
        let exp1_rec = store
            .get_experiment(&exp1_typed)?
            .ok_or("missing exp1 in sqlite")?;
        let exp2_rec = store
            .get_experiment(&exp2_typed)?
            .ok_or("missing exp2 in sqlite")?;
        let slow_rec = store
            .get_experiment(&slow_typed)?
            .ok_or("missing slow_exp in sqlite")?;
        assert_eq!(exp1_rec.status, ExperimentStatus::Failed);
        assert_eq!(exp1_rec.exit_code, Some(1));
        assert_eq!(exp2_rec.status, ExperimentStatus::Succeeded);
        assert_eq!(exp2_rec.exit_code, Some(0));
        assert_eq!(exp2_rec.attempt_number, 2);
        assert_eq!(exp2_rec.parent_exp_id, Some(exp1_typed));
        assert_eq!(slow_rec.status, ExperimentStatus::Succeeded);
        assert_eq!(slow_rec.exit_code, Some(0));
        assert_eq!(slow_rec.idempotency_key.as_deref(), Some(slow_idem_key));
    }

    let (exit_status, _stderr, line_count, max_bytes) = client.finish()?;
    assert!(
        exit_status.success(),
        "server exited non-zero: {exit_status}"
    );
    assert!(line_count >= 10);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);
    eprintln!("repro_lifecycle_zero_polling_max_envelope_bytes={max_bytes}");

    drop(ws);
    assert!(
        !ws_path.exists(),
        "temp workspace leaked: {}",
        ws_path.display()
    );
    Ok(())
}
