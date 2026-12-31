use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use siftrun_core::{AUDIT_SUMMARY_SCHEMA_VERSION, ENVELOPE_VERSION, MAX_ENVELOPE_BYTES};
use siftrun_worker::{
    DEGRADED_AUDIT_TIMEOUT, DEGRADED_BINARY_NOT_FOUND, DEGRADED_MODULE_NOT_INSTALLED,
    MANUSIFT_AUDITOR_ID, MANUSIFT_AUDITOR_PROTOCOL_VERSION, MANUSIFT_REPO_AUDIT_CMD,
    NOOP_AUDITOR_ID,
};

const RPC_TIMEOUT: Duration = Duration::from_secs(15);

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "siftrun_mcp_auditor_e2e_{label}_{}_{nanos}",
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
        extra_env: &[(&str, &str)],
    ) -> Result<Self, Box<dyn Error>> {
        let bin = env!("CARGO_BIN_EXE_siftrun-mcp");
        let mut cmd = Command::new(bin);
        cmd.env_remove("SIFTRUN_WORKSPACE")
            .env_remove("SIFTRUN_CONFIG")
            .env_remove("SIFTRUN_AUDITOR_KIND")
            .env_remove("SIFTRUN_AUDITOR_BIN")
            .env_remove("SIFTRUN_AUDITOR_DIR");
        cmd.arg("--workspace").arg(workspace);
        for arg in extra_args {
            cmd.arg(arg);
        }
        for (key, value) in extra_env {
            cmd.env(key, value);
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
                    "name": "siftrun-auditor-e2e-test",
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

fn toml_path_string(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

#[cfg(unix)]
fn write_executable_script(path: &Path, content: &str) -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::PermissionsExt;

    std::fs::write(path, content)?;
    let mut perms = std::fs::metadata(path)?.permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms)?;
    Ok(())
}

#[cfg(not(unix))]
fn write_executable_script(path: &Path, content: &str) -> Result<(), Box<dyn Error>> {
    std::fs::write(path, content)?;
    Ok(())
}

fn script_path(dir: &Path, name: &str) -> PathBuf {
    #[cfg(windows)]
    {
        dir.join(format!("{name}.cmd"))
    }
    #[cfg(not(windows))]
    {
        dir.join(name)
    }
}

fn create_fake_worker_entry_script(
    dir: &Path,
    name: &str,
    response_fixture: Option<&Path>,
    capture_request: Option<&Path>,
    argv_log: Option<&Path>,
    exit_code: i32,
) -> Result<PathBuf, Box<dyn Error>> {
    let path = script_path(dir, name);
    #[cfg(windows)]
    let content = {
        let argv_step = match argv_log {
            Some(log_path) => format!("echo.%~1>>\"{}\"\r\n", log_path.to_string_lossy()),
            None => String::new(),
        };
        let copy_req_step = match capture_request {
            Some(dst) => format!(
                "if not \"%REQ_FILE%\"==\"\" copy /y \"%REQ_FILE%\" \"{}\" >nul\r\n",
                dst.to_string_lossy()
            ),
            None => String::new(),
        };
        let copy_resp_step = match response_fixture {
            Some(src) => format!(
                "if not \"%RESP_FILE%\"==\"\" copy /y \"{}\" \"%RESP_FILE%\" >nul\r\n",
                src.to_string_lossy()
            ),
            None => String::new(),
        };
        format!(
            "@echo off\r\nset \"REQ_FILE=\"\r\nset \"RESP_FILE=\"\r\n:loop\r\nif \"%~1\"==\"\" goto done\r\n{argv_step}if \"%~1\"==\"--request\" (\r\n  set \"REQ_FILE=%~2\"\r\n)\r\nif \"%~1\"==\"--response\" (\r\n  set \"RESP_FILE=%~2\"\r\n)\r\nshift\r\ngoto loop\r\n:done\r\n{copy_req_step}{copy_resp_step}exit /b {exit_code}\r\n"
        )
    };
    #[cfg(not(windows))]
    let content = {
        let argv_step = match argv_log {
            Some(log_path) => format!(
                "printf '%s\\n' \"$1\" >> \"{}\"\n",
                log_path.to_string_lossy()
            ),
            None => String::new(),
        };
        let copy_req_step = match capture_request {
            Some(dst) => format!(
                "if [ -n \"$req\" ]; then cp \"$req\" \"{}\"; fi\n",
                dst.to_string_lossy()
            ),
            None => String::new(),
        };
        let copy_resp_step = match response_fixture {
            Some(src) => format!(
                "if [ -n \"$resp\" ]; then cp \"{}\" \"$resp\"; fi\n",
                src.to_string_lossy()
            ),
            None => String::new(),
        };
        format!(
            "#!/bin/sh\nreq=\"\"\nresp=\"\"\nwhile [ $# -gt 0 ]; do\n  {argv_step}  if [ \"$1\" = \"--request\" ]; then\n    shift\n    {argv_step}    req=\"$1\"\n  elif [ \"$1\" = \"--response\" ]; then\n    shift\n    {argv_step}    resp=\"$1\"\n  fi\n  shift\ndone\n{copy_req_step}{copy_resp_step}exit {exit_code}\n"
        )
    };
    write_executable_script(&path, &content)?;
    Ok(path)
}

fn create_module_missing_script(dir: &Path, name: &str) -> Result<PathBuf, Box<dyn Error>> {
    let path = script_path(dir, name);
    #[cfg(windows)]
    let content = "@echo off\r\necho ModuleNotFoundError: No module named 'manusift_runtime' 1>&2\r\nexit /b 1\r\n";
    #[cfg(not(windows))]
    let content = "#!/bin/sh\nprintf \"ModuleNotFoundError: No module named 'manusift_runtime'\\n\" >&2\nexit 1\n";
    write_executable_script(&path, content)?;
    Ok(path)
}

fn create_slow_worker_entry_script(
    dir: &Path,
    name: &str,
    response_fixture: &Path,
) -> Result<PathBuf, Box<dyn Error>> {
    let path = script_path(dir, name);
    #[cfg(windows)]
    let content = {
        let resp_str = response_fixture.to_string_lossy();
        format!(
            "@echo off\r\nset \"RESP_FILE=\"\r\n:loop\r\nif \"%~1\"==\"\" goto done\r\nif \"%~1\"==\"--response\" (\r\n  set \"RESP_FILE=%~2\"\r\n)\r\nshift\r\ngoto loop\r\n:done\r\nif not \"%RESP_FILE%\"==\"\" copy /y \"{resp_str}\" \"%RESP_FILE%\" >nul\r\nping -n 6 127.0.0.1 >nul 2>&1\r\nexit /b 0\r\n"
        )
    };
    #[cfg(not(windows))]
    let content = {
        let resp_str = response_fixture.to_string_lossy();
        format!(
            "#!/bin/sh\nresp=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"--response\" ]; then\n    shift\n    resp=\"$1\"\n  fi\n  shift\ndone\nif [ -n \"$resp\" ]; then\n  cp \"{resp_str}\" \"$resp\"\nfi\nsleep 5\nexit 0\n"
        )
    };
    write_executable_script(&path, &content)?;
    Ok(path)
}

fn build_fast_ok_command() -> Vec<String> {
    #[cfg(unix)]
    {
        vec![
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            "echo step=1 loss=0.25".to_owned(),
        ]
    }

    #[cfg(windows)]
    {
        vec![
            "cmd.exe".to_owned(),
            "/C".to_owned(),
            "echo step=1 loss=0.25".to_owned(),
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

#[test]
fn mcp_stdio_omitted_auditor_section_defaults_to_noop() -> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("default_noop")?;
    std::fs::write(
        ws.path().join("siftrun.toml"),
        "config_version = 1\nworkspace_id = \"legacy_v1_lab\"\n",
    )?;

    let mut client = McpStdioClient::spawn(ws.path(), &[], &[])?;
    let _ = client.initialize()?;

    let (ws_env, ws_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!ws_err);
    assert_eq!(ws_env["status"], json!("ok"));
    assert_eq!(
        ws_env["data"]["auditor"]["auditor_id"],
        json!(NOOP_AUDITOR_ID)
    );
    assert_eq!(ws_env["data"]["auditor"]["available"], json!(false));

    let (submit_env, submit_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "legacy_noop_run",
            "command": build_fast_ok_command(),
            "target": { "kind": "local" },
            "run_audit": true
        }),
    )?;
    assert!(!submit_err);
    assert_eq!(submit_env["status"], json!("degraded"));
    assert_eq!(
        submit_env["data"]["audit_summary"]["auditor_id"],
        json!(NOOP_AUDITOR_ID)
    );
    assert_eq!(
        submit_env["data"]["audit_summary"]["verdict"],
        json!("unavailable")
    );

    let exp_id = submit_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp_id")?
        .to_owned();
    let final_env = wait_for_terminal_status(&mut client, &exp_id, Duration::from_secs(15))?;
    assert_eq!(final_env["data"]["current_status"], json!("succeeded"));

    let (status, _, _, max_bytes) = client.finish()?;
    assert!(status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_manusift_missing_binary_and_module_follow_require_audit_policy()
-> Result<(), Box<dyn Error>> {
    let ws_degrade = TempWorkspace::new("missing_bin_degrade")?;
    let missing_bin = ws_degrade.path().join("no_such_manusift_python");
    std::fs::write(
        ws_degrade.path().join("siftrun.toml"),
        format!(
            "config_version = 1\nworkspace_id = \"ms_degrade\"\nrequire_audit = false\n\n[auditor]\nkind = \"manusift\"\nexecutable = \"{}\"\ntimeout_ms = 5000\n",
            toml_path_string(&missing_bin)
        ),
    )?;

    let mut client = McpStdioClient::spawn(ws_degrade.path(), &[], &[])?;
    let _ = client.initialize()?;
    let (ws_env, ws_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!ws_err);
    assert_eq!(ws_env["status"], json!("ok"));
    assert_eq!(
        ws_env["data"]["auditor"]["auditor_id"],
        json!(MANUSIFT_AUDITOR_ID)
    );
    assert_eq!(ws_env["data"]["auditor"]["available"], json!(false));

    let (submit_env, submit_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "degrade_missing_bin",
            "command": build_fast_ok_command(),
            "target": { "kind": "local" },
            "run_audit": true
        }),
    )?;
    assert!(!submit_err);
    assert_eq!(submit_env["status"], json!("degraded"));
    assert_eq!(
        submit_env["data"]["audit_summary"]["auditor_id"],
        json!(MANUSIFT_AUDITOR_ID)
    );
    assert_eq!(
        submit_env["data"]["audit_summary"]["verdict"],
        json!("unavailable")
    );
    assert_eq!(
        submit_env["data"]["audit_summary"]["degraded_reason"],
        json!(DEGRADED_BINARY_NOT_FOUND)
    );
    let exp_id = submit_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp_id")?
        .to_owned();
    let final_env = wait_for_terminal_status(&mut client, &exp_id, Duration::from_secs(15))?;
    assert_eq!(final_env["data"]["current_status"], json!("succeeded"));
    let (status, _, _, max_bytes) = client.finish()?;
    assert!(status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);

    let ws_strict_bin = TempWorkspace::new("missing_bin_strict")?;
    let strict_missing_bin = ws_strict_bin.path().join("no_such_manusift_python");
    std::fs::write(
        ws_strict_bin.path().join("siftrun.toml"),
        format!(
            "config_version = 1\nworkspace_id = \"ms_strict\"\nrequire_audit = true\n\n[auditor]\nkind = \"manusift\"\nexecutable = \"{}\"\n",
            toml_path_string(&strict_missing_bin)
        ),
    )?;
    let mut strict_client = McpStdioClient::spawn(ws_strict_bin.path(), &[], &[])?;
    let _ = strict_client.initialize()?;
    let (strict_ws_env, strict_ws_err) = strict_client.call_tool("workspace_status", json!({}))?;
    assert!(!strict_ws_err);
    assert_eq!(strict_ws_env["status"], json!("degraded"));
    let (strict_submit, strict_submit_err) = strict_client.call_tool(
        "exp_submit",
        json!({
            "name": "strict_missing_bin",
            "command": build_fast_ok_command(),
            "target": { "kind": "local" },
            "run_audit": true
        }),
    )?;
    assert!(strict_submit_err);
    assert_eq!(strict_submit["status"], json!("error"));
    assert_eq!(strict_submit["error"]["code"], json!("AUDITOR_UNAVAILABLE"));
    let (status, _, _, max_bytes) = strict_client.finish()?;
    assert!(status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);

    let ws_no_mod = TempWorkspace::new("missing_module")?;
    let no_mod_script = create_module_missing_script(ws_no_mod.path(), "fake_no_mod")?;
    std::fs::write(
        ws_no_mod.path().join("siftrun.toml"),
        format!(
            "config_version = 1\nworkspace_id = \"ms_no_mod\"\nrequire_audit = false\n\n[auditor]\nkind = \"manusift\"\nexecutable = \"{}\"\nprefix_args = []\n",
            toml_path_string(&no_mod_script)
        ),
    )?;
    let mut no_mod_client = McpStdioClient::spawn(ws_no_mod.path(), &[], &[])?;
    let _ = no_mod_client.initialize()?;
    let (no_mod_submit, no_mod_err) = no_mod_client.call_tool(
        "exp_submit",
        json!({
            "name": "degrade_missing_module",
            "command": build_fast_ok_command(),
            "target": { "kind": "local" },
            "run_audit": true
        }),
    )?;
    assert!(!no_mod_err);
    assert_eq!(no_mod_submit["status"], json!("degraded"));
    assert_eq!(
        no_mod_submit["data"]["audit_summary"]["degraded_reason"],
        json!(DEGRADED_MODULE_NOT_INSTALLED)
    );
    let no_mod_exp_id = no_mod_submit["data"]["exp_id"]
        .as_str()
        .ok_or("missing no_mod exp_id")?
        .to_owned();
    let no_mod_final =
        wait_for_terminal_status(&mut no_mod_client, &no_mod_exp_id, Duration::from_secs(15))?;
    assert_eq!(no_mod_final["data"]["current_status"], json!("succeeded"));
    let (status, _, _, max_bytes) = no_mod_client.finish()?;
    assert!(status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);

    let ws_no_mod_strict = TempWorkspace::new("missing_module_strict")?;
    let no_mod_strict_script =
        create_module_missing_script(ws_no_mod_strict.path(), "fake_no_mod_strict")?;
    std::fs::write(
        ws_no_mod_strict.path().join("siftrun.toml"),
        format!(
            "config_version = 1\nworkspace_id = \"ms_no_mod_strict\"\nrequire_audit = true\n\n[auditor]\nkind = \"manusift\"\nexecutable = \"{}\"\nprefix_args = []\n",
            toml_path_string(&no_mod_strict_script)
        ),
    )?;
    let mut no_mod_strict_client = McpStdioClient::spawn(ws_no_mod_strict.path(), &[], &[])?;
    let _ = no_mod_strict_client.initialize()?;
    let (blocked_env, blocked_err) = no_mod_strict_client.call_tool(
        "exp_submit",
        json!({
            "name": "strict_missing_module",
            "command": build_fast_ok_command(),
            "target": { "kind": "local" },
            "run_audit": true
        }),
    )?;
    assert!(blocked_err);
    assert_eq!(blocked_env["status"], json!("error"));
    assert_eq!(blocked_env["error"]["code"], json!("AUDITOR_UNAVAILABLE"));
    let (status, _, _, max_bytes) = no_mod_strict_client.finish()?;
    assert!(status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_fake_worker_entry_returns_parsed_audit_summary_with_clean_stdout()
-> Result<(), Box<dyn Error>> {
    let ws = TempWorkspace::new("worker_entry_warn_and_fail")?;
    let warn_fixture = ws.path().join("repo_audit_warn.json");
    std::fs::write(
        &warn_fixture,
        r#"{
            "ok": true,
            "result": {
                "escalations": [
                    {
                        "code": "SEED_UNPINNED",
                        "blocking": false,
                        "gate": "reproducibility",
                        "question": "Pin random seed before submission"
                    }
                ],
                "portability_hazards": [
                    {
                        "kind": "hardcoded_abs_path",
                        "file": "train.py",
                        "line": 14,
                        "detail": "Absolute dataset path detected"
                    }
                ],
                "undeclared_imports": ["einops"],
                "notebook_audit": [
                    {"file": "explore.ipynb", "has_hazards": true}
                ],
                "risk_flags": ["no_lockfile"]
            }
        }"#,
    )?;
    let captured_req = ws.path().join("captured_request.json");
    let argv_log = ws.path().join("argv.log");
    let warn_script = create_fake_worker_entry_script(
        ws.path(),
        "fake_worker_warn",
        Some(&warn_fixture),
        Some(&captured_req),
        Some(&argv_log),
        0,
    )?;

    std::fs::write(
        ws.path().join("siftrun.toml"),
        format!(
            "config_version = 1\nworkspace_id = \"ms_live_warn\"\nrequire_audit = true\n\n[auditor]\nkind = \"manusift\"\nexecutable = \"{}\"\nprefix_args = []\ntimeout_ms = 10000\n",
            toml_path_string(&warn_script)
        ),
    )?;

    let mut client = McpStdioClient::spawn(ws.path(), &[], &[])?;
    let _ = client.initialize()?;

    let (ws_env, ws_err) = client.call_tool("workspace_status", json!({}))?;
    assert!(!ws_err);
    assert_eq!(ws_env["status"], json!("ok"));
    assert_eq!(
        ws_env["data"]["auditor"]["auditor_id"],
        json!(MANUSIFT_AUDITOR_ID)
    );
    assert_eq!(ws_env["data"]["auditor"]["available"], json!(true));

    let (submit_env, submit_err) = client.call_tool(
        "exp_submit",
        json!({
            "name": "worker_entry_warn_run",
            "command": build_fast_ok_command(),
            "target": { "kind": "local" },
            "run_audit": true
        }),
    )?;
    assert!(!submit_err);
    assert_eq!(submit_env["status"], json!("ok"));
    let summary = &submit_env["data"]["audit_summary"];
    assert_eq!(
        summary["schema_version"],
        json!(AUDIT_SUMMARY_SCHEMA_VERSION)
    );
    assert_eq!(summary["auditor_id"], json!(MANUSIFT_AUDITOR_ID));
    assert_eq!(
        summary["auditor_version"],
        json!(MANUSIFT_AUDITOR_PROTOCOL_VERSION)
    );
    assert_eq!(summary["verdict"], json!("warn"));
    assert_eq!(summary["findings_total"], json!(5));
    let findings = summary["findings"]
        .as_array()
        .ok_or("missing findings array")?;
    assert_eq!(findings.len(), 5);
    assert!(
        findings
            .iter()
            .any(|item| item["rule_id"] == json!("portability.hardcoded_abs_path"))
    );
    assert!(
        findings
            .iter()
            .any(|item| item["rule_id"] == json!("dependency.undeclared_import"))
    );

    let req_json: Value = serde_json::from_str(&std::fs::read_to_string(&captured_req)?)?;
    assert_eq!(req_json["cmd"], json!(MANUSIFT_REPO_AUDIT_CMD));
    assert!(
        req_json["cas_root"]
            .as_str()
            .is_some_and(|val| !val.trim().is_empty())
    );
    let recorded_argv: Vec<String> = std::fs::read_to_string(&argv_log)?
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect();
    assert!(recorded_argv.iter().any(|arg| arg == "--request"));
    assert!(recorded_argv.iter().any(|arg| arg == "--response"));
    assert!(recorded_argv.iter().any(|arg| arg == "--event-port"));
    assert!(recorded_argv.iter().any(|arg| arg == "0"));

    let exp_id = submit_env["data"]["exp_id"]
        .as_str()
        .ok_or("missing exp_id")?
        .to_owned();
    let final_env = wait_for_terminal_status(&mut client, &exp_id, Duration::from_secs(15))?;
    assert_eq!(final_env["data"]["current_status"], json!("succeeded"));

    let (status, _, line_count, max_bytes) = client.finish()?;
    assert!(status.success());
    assert!(line_count >= 4);
    assert!(max_bytes > 0 && max_bytes <= MAX_ENVELOPE_BYTES);

    let ws_fail = TempWorkspace::new("worker_entry_fail")?;
    std::fs::write(
        ws_fail.path().join("siftrun.toml"),
        "config_version = 1\nworkspace_id = \"ms_live_fail\"\nrequire_audit = true\n",
    )?;
    let fail_fixture = ws_fail.path().join("repo_audit_fail.json");
    std::fs::write(
        &fail_fixture,
        r#"{
            "ok": true,
            "result": {
                "escalations": [
                    {
                        "code": "DATA_LEAKAGE",
                        "blocking": true,
                        "gate": "integrity",
                        "question": "Test split leaks into training pipeline"
                    }
                ]
            }
        }"#,
    )?;
    let fail_script = create_fake_worker_entry_script(
        ws_fail.path(),
        "fake_worker_fail",
        Some(&fail_fixture),
        None,
        None,
        0,
    )?;
    let fail_script_str = fail_script.to_string_lossy().into_owned();
    let mut fail_client = McpStdioClient::spawn(
        ws_fail.path(),
        &[
            "--auditor-kind=manusift",
            &format!("--auditor-bin={fail_script_str}"),
        ],
        &[],
    )?;
    let _ = fail_client.initialize()?;

    let (fail_submit, fail_err) = fail_client.call_tool(
        "exp_submit",
        json!({
            "name": "worker_entry_fail_run",
            "command": build_fast_ok_command(),
            "target": { "kind": "local" },
            "run_audit": true
        }),
    )?;
    assert!(!fail_err);
    assert_eq!(fail_submit["status"], json!("degraded"));
    assert_eq!(fail_submit["data"]["status"], json!("failed"));
    assert_eq!(
        fail_submit["data"]["audit_summary"]["verdict"],
        json!("fail")
    );
    assert_eq!(
        fail_submit["data"]["audit_summary"]["findings"][0]["rule_id"],
        json!("DATA_LEAKAGE")
    );
    let (status, _, _, max_bytes) = fail_client.finish()?;
    assert!(status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_cli_env_precedence_timeout_and_auditor_dir_wiring() -> Result<(), Box<dyn Error>> {
    let ws_env = TempWorkspace::new("env_and_cli_precedence")?;
    let pass_fixture = ws_env.path().join("pass.json");
    std::fs::write(&pass_fixture, r#"{"ok":true,"result":{}}"#)?;
    let pass_script = create_fake_worker_entry_script(
        ws_env.path(),
        "fake_worker_pass",
        Some(&pass_fixture),
        None,
        None,
        0,
    )?;
    let pass_script_str = pass_script.to_string_lossy().into_owned();

    let mut env_client = McpStdioClient::spawn(
        ws_env.path(),
        &[],
        &[
            ("SIFTRUN_AUDITOR_KIND", "manusift"),
            ("SIFTRUN_AUDITOR_BIN", &pass_script_str),
        ],
    )?;
    let _ = env_client.initialize()?;
    let (env_ws_status, env_ws_err) = env_client.call_tool("workspace_status", json!({}))?;
    assert!(!env_ws_err);
    assert_eq!(
        env_ws_status["data"]["auditor"]["auditor_id"],
        json!(MANUSIFT_AUDITOR_ID)
    );
    assert_eq!(env_ws_status["data"]["auditor"]["available"], json!(true));
    let (env_submit, env_submit_err) = env_client.call_tool(
        "exp_submit",
        json!({
            "name": "env_override_pass",
            "command": build_fast_ok_command(),
            "target": { "kind": "local" },
            "run_audit": true
        }),
    )?;
    assert!(!env_submit_err);
    assert_eq!(env_submit["status"], json!("ok"));
    assert_eq!(
        env_submit["data"]["audit_summary"]["verdict"],
        json!("pass")
    );
    let env_exp_id = env_submit["data"]["exp_id"]
        .as_str()
        .ok_or("missing env exp_id")?
        .to_owned();
    let _ = wait_for_terminal_status(&mut env_client, &env_exp_id, Duration::from_secs(15))?;
    let (status, _, _, max_bytes) = env_client.finish()?;
    assert!(status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);

    let mut cli_override_client = McpStdioClient::spawn(
        ws_env.path(),
        &["--auditor-kind", "noop"],
        &[
            ("SIFTRUN_AUDITOR_KIND", "manusift"),
            ("SIFTRUN_AUDITOR_BIN", &pass_script_str),
        ],
    )?;
    let _ = cli_override_client.initialize()?;
    let (cli_ws_status, cli_ws_err) =
        cli_override_client.call_tool("workspace_status", json!({}))?;
    assert!(!cli_ws_err);
    assert_eq!(
        cli_ws_status["data"]["auditor"]["auditor_id"],
        json!(NOOP_AUDITOR_ID)
    );
    let (status, _, _, max_bytes) = cli_override_client.finish()?;
    assert!(status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);

    let ws_dir = TempWorkspace::new("auditor_dir_venv")?;
    let fake_repo = ws_dir.path().join("fake_manusift_repo");
    let venv_python = if cfg!(windows) {
        fake_repo.join(".venv").join("Scripts").join("python.exe")
    } else {
        fake_repo.join(".venv").join("bin").join("python")
    };
    if let Some(parent) = venv_python.parent() {
        std::fs::create_dir_all(parent)?;
    }
    write_executable_script(&venv_python, "#!/bin/sh\nexit 0\n")?;
    let fake_repo_str = fake_repo.to_string_lossy().into_owned();

    let mut dir_client = McpStdioClient::spawn(
        ws_dir.path(),
        &[
            "--auditor-kind",
            "manusift",
            "--auditor-dir",
            &fake_repo_str,
        ],
        &[],
    )?;
    let _ = dir_client.initialize()?;
    let (dir_ws_status, dir_ws_err) = dir_client.call_tool("workspace_status", json!({}))?;
    assert!(!dir_ws_err);
    assert_eq!(
        dir_ws_status["data"]["auditor"]["auditor_id"],
        json!(MANUSIFT_AUDITOR_ID)
    );
    assert_eq!(dir_ws_status["data"]["auditor"]["available"], json!(true));
    let (status, _, _, max_bytes) = dir_client.finish()?;
    assert!(status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);

    let mut dir_autoinfer_client =
        McpStdioClient::spawn(ws_dir.path(), &["--auditor-dir", &fake_repo_str], &[])?;
    let _ = dir_autoinfer_client.initialize()?;
    let (autoinfer_ws_status, autoinfer_ws_err) =
        dir_autoinfer_client.call_tool("workspace_status", json!({}))?;
    assert!(!autoinfer_ws_err);
    assert_eq!(
        autoinfer_ws_status["data"]["auditor"]["auditor_id"],
        json!(MANUSIFT_AUDITOR_ID)
    );
    assert_eq!(
        autoinfer_ws_status["data"]["auditor"]["available"],
        json!(true)
    );
    let (status, _, _, max_bytes) = dir_autoinfer_client.finish()?;
    assert!(status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);

    let ws_timeout = TempWorkspace::new("auditor_timeout_cfg")?;
    let slow_fixture = ws_timeout.path().join("slow.json");
    std::fs::write(&slow_fixture, r#"{"ok":true,"result":{}}"#)?;
    let slow_script =
        create_slow_worker_entry_script(ws_timeout.path(), "fake_slow_worker", &slow_fixture)?;
    std::fs::write(
        ws_timeout.path().join("siftrun.toml"),
        format!(
            "config_version = 1\nworkspace_id = \"ms_timeout\"\nrequire_audit = false\n\n[auditor]\nkind = \"manusift\"\nexecutable = \"{}\"\nprefix_args = []\ntimeout_ms = 250\n",
            toml_path_string(&slow_script)
        ),
    )?;
    let mut timeout_client = McpStdioClient::spawn(ws_timeout.path(), &[], &[])?;
    let _ = timeout_client.initialize()?;
    let started = Instant::now();
    let (timeout_submit, timeout_err) = timeout_client.call_tool(
        "exp_submit",
        json!({
            "name": "slow_audit_degrade",
            "command": build_fast_ok_command(),
            "target": { "kind": "local" },
            "run_audit": true
        }),
    )?;
    assert!(started.elapsed() < Duration::from_secs(4));
    assert!(!timeout_err);
    assert_eq!(timeout_submit["status"], json!("degraded"));
    assert_eq!(
        timeout_submit["data"]["audit_summary"]["degraded_reason"],
        json!(DEGRADED_AUDIT_TIMEOUT)
    );
    let timeout_exp_id = timeout_submit["data"]["exp_id"]
        .as_str()
        .ok_or("missing timeout exp_id")?
        .to_owned();
    let final_timeout = wait_for_terminal_status(
        &mut timeout_client,
        &timeout_exp_id,
        Duration::from_secs(15),
    )?;
    assert_eq!(final_timeout["data"]["current_status"], json!("succeeded"));
    let (status, _, _, max_bytes) = timeout_client.finish()?;
    assert!(status.success());
    assert!(max_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}

#[test]
fn mcp_stdio_invalid_auditor_config_fails_closed_with_zero_stdout() -> Result<(), Box<dyn Error>> {
    let bin = env!("CARGO_BIN_EXE_siftrun-mcp");

    let ws_bad_kind = TempWorkspace::new("invalid_auditor_kind")?;
    std::fs::write(
        ws_bad_kind.path().join("siftrun.toml"),
        "config_version = 1\nworkspace_id = \"bad_kind\"\n\n[auditor]\nkind = \"legacy_screen\"\n",
    )?;
    let out_bad_kind = Command::new(bin)
        .env_remove("SIFTRUN_AUDITOR_KIND")
        .env_remove("SIFTRUN_AUDITOR_BIN")
        .env_remove("SIFTRUN_AUDITOR_DIR")
        .arg("--workspace")
        .arg(ws_bad_kind.path())
        .stdin(Stdio::null())
        .output()?;
    assert!(!out_bad_kind.status.success());
    assert!(out_bad_kind.stdout.is_empty());
    assert!(!out_bad_kind.stderr.is_empty());

    let ws_zero_timeout = TempWorkspace::new("zero_timeout_cli")?;
    std::fs::write(
        ws_zero_timeout.path().join("siftrun.toml"),
        "config_version = 1\nworkspace_id = \"zero_timeout\"\n\n[auditor]\nkind = \"manusift\"\ntimeout_ms = 0\n",
    )?;
    let out_zero_timeout = Command::new(bin)
        .env_remove("SIFTRUN_AUDITOR_KIND")
        .env_remove("SIFTRUN_AUDITOR_BIN")
        .env_remove("SIFTRUN_AUDITOR_DIR")
        .arg("--workspace")
        .arg(ws_zero_timeout.path())
        .stdin(Stdio::null())
        .output()?;
    assert!(!out_zero_timeout.status.success());
    assert!(out_zero_timeout.stdout.is_empty());

    let ws_bad_cli = TempWorkspace::new("bad_cli_kind")?;
    let out_bad_cli = Command::new(bin)
        .env_remove("SIFTRUN_AUDITOR_KIND")
        .env_remove("SIFTRUN_AUDITOR_BIN")
        .env_remove("SIFTRUN_AUDITOR_DIR")
        .arg("--workspace")
        .arg(ws_bad_cli.path())
        .arg("--auditor-kind=unknown")
        .stdin(Stdio::null())
        .output()?;
    assert!(!out_bad_cli.status.success());
    assert!(out_bad_cli.stdout.is_empty());

    let out_bad_env = Command::new(bin)
        .env("SIFTRUN_AUDITOR_KIND", "unknown")
        .env_remove("SIFTRUN_AUDITOR_BIN")
        .env_remove("SIFTRUN_AUDITOR_DIR")
        .arg("--workspace")
        .arg(ws_bad_cli.path())
        .stdin(Stdio::null())
        .output()?;
    assert!(!out_bad_env.status.success());
    assert!(out_bad_env.stdout.is_empty());
    Ok(())
}
