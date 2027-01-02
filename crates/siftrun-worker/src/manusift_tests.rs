use std::collections::BTreeMap;
use std::error::Error;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use siftrun_core::{
    AUDIT_SUMMARY_SCHEMA_VERSION, AuditMode, AuditRequest, AuditSeverity, AuditVerdict,
    CommandExecutor, EnvelopeStatus, ErrorCode, ExecTargetSpec, ExpSubmitInput, ExperimentStatus,
    ExperimentStore, LogStream, MAX_AUDIT_FINDINGS_INLINE, MAX_ENVELOPE_BYTES, PaperAuditor,
    RequestId, WorkspaceConfig, WorkspaceId, WorkspaceStatusInput,
};

use crate::auditor::{
    DEGRADED_AUDIT_TIMEOUT, DEGRADED_BINARY_NOT_FOUND, DEGRADED_INVALID_JSON,
    DEGRADED_MODULE_NOT_INSTALLED, MANUSIFT_AUDITOR_ID, MANUSIFT_AUDITOR_PROTOCOL_VERSION,
    MANUSIFT_REPO_AUDIT_CMD, MAX_MANUSIFT_OUTPUT_BYTES, ManuSiftAdapter, ManuSiftAdapterConfig,
};
use crate::config::WorkerConfig;
use crate::runtime::{WorkerRuntime, executors_from_iter};
use crate::test_doubles::{FakeClock, FakeExecutor, FakeLogProcessor, InMemoryStore};

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let path = std::env::temp_dir().join(format!(
            "siftrun_manusift_worker_test_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn run_async<F: Future>(future: F) -> Result<F::Output, Box<dyn Error>> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    Ok(rt.block_on(future))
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

fn fake_script_config(script: &Path, prefix_args: Vec<String>) -> ManuSiftAdapterConfig {
    #[cfg(windows)]
    {
        ManuSiftAdapterConfig::new(script, prefix_args)
    }
    #[cfg(not(windows))]
    {
        let mut args = Vec::with_capacity(prefix_args.len() + 1);
        args.push(script.to_string_lossy().into_owned());
        args.extend(prefix_args);
        ManuSiftAdapterConfig::new("sh", args)
    }
}

fn count_dir_entries(dir: &Path) -> Result<usize, Box<dyn Error>> {
    let mut count = 0usize;
    for entry in std::fs::read_dir(dir)? {
        let _ = entry?;
        count += 1;
    }
    Ok(count)
}

fn make_worker_config(
    root: PathBuf,
    require_audit: bool,
    audit_timeout_ms: u64,
) -> Result<WorkerConfig, Box<dyn Error>> {
    let mut ws = WorkspaceConfig::default_for_workspace(WorkspaceId::new("lab_ws")?);
    ws.require_audit = require_audit;
    Ok(WorkerConfig::from_workspace(root, ws).with_audit_timeout_ms(audit_timeout_ms))
}

fn sample_submit_input(name: &str) -> ExpSubmitInput {
    ExpSubmitInput {
        name: name.to_owned(),
        command: vec!["python".to_owned(), "train.py".to_owned()],
        cwd_rel: Some(".".to_owned()),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: Some(60),
        run_audit: Some(true),
        idempotency_key: None,
        wait_secs: None,
        capture_artifacts: None,
        guard: None,
        gpu_policy: None,
    }
}

#[test]
fn manusift_worker_entry_parses_repo_audit_findings_derives_verdict_and_clamps_to_16()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempDirGuard::new("parse_and_clamp")?;
        let audit_tmp = temp.path.join("audit_tmp");
        std::fs::create_dir_all(&audit_tmp)?;

        let mut hazards = Vec::new();
        for idx in 0..18u32 {
            hazards.push(format!(
                r#"{{"kind":"hardcoded_path_{idx}","file":"src/run_{idx}.py","line":{},"detail":"non-portable path {idx}"}}"#,
                idx + 1
            ));
        }
        let response_json = format!(
            r#"{{
                "ok": true,
                "result": {{
                    "escalations": [
                        {{"code": "DATA_LEAKAGE", "blocking": true, "gate": "integrity", "question": "Split overlap detected"}},
                        {{"code": "SEED_MISSING", "blocking": false, "gate": "repro", "remediation": "Pin RNG seed"}}
                    ],
                    "portability_hazards": [{}],
                    "undeclared_imports": ["einops"],
                    "notebook_audit": [
                        {{"file": "analysis.ipynb", "has_hazards": true}},
                        {{"file": "summary.ipynb", "has_hazards": false}}
                    ],
                    "risk_flags": ["no_lockfile", "missing_dependency_manifest", "unpinned_git_dep"]
                }}
            }}"#,
            hazards.join(",")
        );
        let resp_fixture = temp.path.join("response_fixture.json");
        std::fs::write(&resp_fixture, response_json)?;
        let bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_worker_clamp",
            Some(&resp_fixture),
            None,
            None,
            0,
        )?;

        let adapter = ManuSiftAdapter::new(
            fake_script_config(&bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        assert_eq!(adapter.auditor_id(), MANUSIFT_AUDITOR_ID);
        assert!(adapter.is_available());

        let request = AuditRequest {
            workspace_root: temp.path.clone(),
            target_paths: vec![temp.path.clone()],
            mode: AuditMode::DeterministicStatic,
            timeout_ms: 30_000,
        };
        let summary = adapter.audit(&request).await?;
        assert_eq!(summary.schema_version, AUDIT_SUMMARY_SCHEMA_VERSION);
        assert_eq!(summary.auditor_id, MANUSIFT_AUDITOR_ID);
        assert_eq!(
            summary.auditor_version.as_deref(),
            Some(MANUSIFT_AUDITOR_PROTOCOL_VERSION)
        );
        assert_eq!(summary.verdict, AuditVerdict::Fail);
        assert_eq!(summary.findings_total, 25);
        assert_eq!(summary.findings.len(), MAX_AUDIT_FINDINGS_INLINE);
        assert_eq!(summary.findings[0].severity, AuditSeverity::Critical);
        assert_eq!(summary.findings[0].rule_id, "DATA_LEAKAGE");
        assert_eq!(summary.findings[0].location.as_deref(), Some("integrity"));
        assert_eq!(summary.findings[0].summary, "Split overlap detected");
        for pair in summary.findings.windows(2) {
            assert!(pair[0].severity >= pair[1].severity);
        }
        assert!(summary.degraded_reason.is_none());
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn manusift_worker_entry_writes_valid_request_json_with_cas_root_and_cleans_temp_dir()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempDirGuard::new("request_json_cas")?;
        let audit_tmp = temp.path.join("audit_tmp");
        let target_subdir = temp.path.join("paper_repo");
        std::fs::create_dir_all(&audit_tmp)?;
        std::fs::create_dir_all(&target_subdir)?;
        let target_file = target_subdir.join("main.py");
        std::fs::write(&target_file, b"print('ok')\n")?;

        let resp_fixture = temp.path.join("pass_resp.json");
        std::fs::write(
            &resp_fixture,
            r#"{"ok":true,"result":{"risk_flags":["no_lockfile"]}}"#,
        )?;
        let captured_req = temp.path.join("captured_request.json");
        let argv_log = temp.path.join("argv.log");
        let bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_worker_req",
            Some(&resp_fixture),
            Some(&captured_req),
            Some(&argv_log),
            0,
        )?;

        let adapter = ManuSiftAdapter::new(
            fake_script_config(&bin, vec!["--marker".to_owned()]).with_temp_dir(audit_tmp.clone()),
        );
        let request = AuditRequest {
            workspace_root: temp.path.clone(),
            target_paths: vec![target_file.clone()],
            mode: AuditMode::DeterministicStatic,
            timeout_ms: 30_000,
        };
        let summary = adapter.audit(&request).await?;
        assert_eq!(summary.verdict, AuditVerdict::Pass);
        assert_eq!(summary.findings_total, 1);
        assert_eq!(summary.findings[0].rule_id, "risk_flag.no_lockfile");
        assert_eq!(summary.findings[0].severity, AuditSeverity::Info);
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);

        let req_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&captured_req)?)?;
        let job_id = req_json
            .get("job_id")
            .and_then(serde_json::Value::as_str)
            .ok_or("missing job_id")?;
        assert!(job_id.starts_with("siftrun-audit-"));
        assert_eq!(
            req_json.get("cmd").and_then(serde_json::Value::as_str),
            Some(MANUSIFT_REPO_AUDIT_CMD)
        );
        let repo_path = req_json
            .get("params")
            .and_then(|p| p.get("repo_path"))
            .and_then(serde_json::Value::as_str)
            .ok_or("missing params.repo_path")?;
        assert_eq!(
            std::fs::canonicalize(Path::new(repo_path))?,
            std::fs::canonicalize(&target_subdir)?
        );
        let cas_root = req_json
            .get("cas_root")
            .and_then(serde_json::Value::as_str)
            .ok_or("missing cas_root")?;
        assert!(!cas_root.trim().is_empty());
        assert!(Path::new(cas_root).ends_with("cas"));

        let recorded_argv: Vec<String> = std::fs::read_to_string(&argv_log)?
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_owned)
            .collect();
        assert_eq!(recorded_argv.len(), 7);
        assert_eq!(recorded_argv[0], "--marker");
        assert_eq!(recorded_argv[1], "--request");
        assert!(recorded_argv[2].ends_with("request.json"));
        assert_eq!(recorded_argv[3], "--response");
        assert!(recorded_argv[4].ends_with("response.json"));
        assert_eq!(recorded_argv[5], "--event-port");
        assert_eq!(recorded_argv[6], "0");
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn manusift_worker_entry_degrades_on_binary_missing_and_module_not_installed()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempDirGuard::new("missing_and_module")?;
        let audit_tmp = temp.path.join("audit_tmp");
        std::fs::create_dir_all(&audit_tmp)?;
        let request = AuditRequest {
            workspace_root: temp.path.clone(),
            target_paths: vec![temp.path.clone()],
            mode: AuditMode::DeterministicStatic,
            timeout_ms: 30_000,
        };

        let missing_explicit = temp.path.join("nonexistent_python_bin_999");
        let missing_adapter = ManuSiftAdapter::new(
            ManuSiftAdapterConfig::for_python(&missing_explicit).with_temp_dir(audit_tmp.clone()),
        );
        assert!(!missing_adapter.is_available());
        let missing_summary = missing_adapter.audit(&request).await?;
        assert_eq!(missing_summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            missing_summary.degraded_reason.as_deref(),
            Some(DEGRADED_BINARY_NOT_FOUND)
        );
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);

        let missing_bare = ManuSiftAdapter::new(
            ManuSiftAdapterConfig::for_python("nonexistent_manusift_python_999999")
                .with_temp_dir(audit_tmp.clone()),
        );
        assert!(!missing_bare.is_available());
        let bare_summary = missing_bare.audit(&request).await?;
        assert_eq!(bare_summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            bare_summary.degraded_reason.as_deref(),
            Some(DEGRADED_BINARY_NOT_FOUND)
        );

        let no_mod_bin = create_module_missing_script(&temp.path, "fake_no_module")?;
        let no_mod_adapter = ManuSiftAdapter::new(
            fake_script_config(&no_mod_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        assert!(no_mod_adapter.is_available());
        let no_mod_summary = no_mod_adapter.audit(&request).await?;
        assert_eq!(no_mod_summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            no_mod_summary.degraded_reason.as_deref(),
            Some(DEGRADED_MODULE_NOT_INSTALLED)
        );
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn manusift_worker_entry_degrades_on_ok_false_nonzero_exit_and_invalid_json()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempDirGuard::new("error_paths")?;
        let audit_tmp = temp.path.join("audit_tmp");
        std::fs::create_dir_all(&audit_tmp)?;
        let request = AuditRequest {
            workspace_root: temp.path.clone(),
            target_paths: vec![temp.path.clone()],
            mode: AuditMode::DeterministicStatic,
            timeout_ms: 30_000,
        };

        let ok_false_fixture = temp.path.join("ok_false.json");
        std::fs::write(
            &ok_false_fixture,
            r#"{"ok":false,"error":"repo_path does not exist"}"#,
        )?;
        let ok_false_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_ok_false",
            Some(&ok_false_fixture),
            None,
            None,
            1,
        )?;
        let ok_false_adapter = ManuSiftAdapter::new(
            fake_script_config(&ok_false_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let ok_false_summary = ok_false_adapter.audit(&request).await?;
        assert_eq!(ok_false_summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            ok_false_summary.degraded_reason.as_deref(),
            Some("worker_entry_error:repo_path does not exist")
        );
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);

        let nonzero_bin =
            create_fake_worker_entry_script(&temp.path, "fake_exit_4", None, None, None, 4)?;
        let nonzero_adapter = ManuSiftAdapter::new(
            fake_script_config(&nonzero_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let nonzero_summary = nonzero_adapter.audit(&request).await?;
        assert_eq!(nonzero_summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            nonzero_summary.degraded_reason.as_deref(),
            Some("exit_code:4")
        );
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);

        let bad_json_fixture = temp.path.join("bad.json");
        std::fs::write(&bad_json_fixture, b"{not valid json")?;
        let bad_json_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_bad_json",
            Some(&bad_json_fixture),
            None,
            None,
            0,
        )?;
        let bad_json_adapter = ManuSiftAdapter::new(
            fake_script_config(&bad_json_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let bad_json_summary = bad_json_adapter.audit(&request).await?;
        assert_eq!(bad_json_summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            bad_json_summary.degraded_reason.as_deref(),
            Some(DEGRADED_INVALID_JSON)
        );
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);

        let missing_resp_bin =
            create_fake_worker_entry_script(&temp.path, "fake_missing_resp", None, None, None, 0)?;
        let missing_resp_adapter = ManuSiftAdapter::new(
            fake_script_config(&missing_resp_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let missing_resp_summary = missing_resp_adapter.audit(&request).await?;
        assert_eq!(missing_resp_summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            missing_resp_summary.degraded_reason.as_deref(),
            Some(DEGRADED_INVALID_JSON)
        );

        let oversized_fixture = temp.path.join("oversized.json");
        let pad = "x".repeat(MAX_MANUSIFT_OUTPUT_BYTES + 128);
        std::fs::write(
            &oversized_fixture,
            format!(r#"{{"ok":true,"result":{{"risk_flags":["{pad}"]}}}}"#),
        )?;
        let oversized_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_oversized",
            Some(&oversized_fixture),
            None,
            None,
            0,
        )?;
        let oversized_adapter = ManuSiftAdapter::new(
            fake_script_config(&oversized_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let oversized_summary = oversized_adapter.audit(&request).await?;
        assert_eq!(oversized_summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            oversized_summary.degraded_reason.as_deref(),
            Some(DEGRADED_INVALID_JSON)
        );
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn manusift_worker_entry_enforces_timeout_and_cleans_up_temp_dir() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempDirGuard::new("timeout_cleanup")?;
        let audit_tmp = temp.path.join("audit_tmp");
        std::fs::create_dir_all(&audit_tmp)?;

        let resp_fixture = temp.path.join("slow_resp.json");
        std::fs::write(&resp_fixture, r#"{"ok":true,"result":{}}"#)?;
        let slow_bin =
            create_slow_worker_entry_script(&temp.path, "fake_slow_worker", &resp_fixture)?;

        let adapter = ManuSiftAdapter::new(
            fake_script_config(&slow_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let request = AuditRequest {
            workspace_root: temp.path.clone(),
            target_paths: vec![temp.path.clone()],
            mode: AuditMode::DeterministicStatic,
            timeout_ms: 250,
        };

        let started = Instant::now();
        let summary = adapter.audit(&request).await?;
        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(summary.auditor_id, MANUSIFT_AUDITOR_ID);
        assert_eq!(summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            summary.degraded_reason.as_deref(),
            Some(DEGRADED_AUDIT_TIMEOUT)
        );
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn worker_runtime_with_missing_manusift_degrades_or_blocks_by_policy() -> Result<(), Box<dyn Error>>
{
    run_async(async {
        let temp = TempDirGuard::new("runtime_missing_policy")?;
        let missing_bin = temp.path.join("missing_manusift_python");

        let store_degrade = Arc::new(InMemoryStore::new());
        let executor_degrade = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"step=1 loss=0.42\n".to_vec())],
            Some(0),
            Some(7001),
        ));
        let runtime_degrade = WorkerRuntime::new(
            Arc::clone(&store_degrade) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor_degrade) as Arc<dyn CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(ManuSiftAdapter::new(ManuSiftAdapterConfig::for_python(
                &missing_bin,
            ))),
            Arc::new(FakeClock::new(1_700_000_020_000)),
            make_worker_config(temp.path.clone(), false, 2_000)?,
        )?;

        let status_degrade = runtime_degrade
            .workspace_status(
                RequestId::new("req_ms_status_1")?,
                WorkspaceStatusInput::default(),
            )
            .await;
        assert_eq!(status_degrade.status, EnvelopeStatus::Ok);
        let ws_data = status_degrade.data.ok_or("missing workspace status data")?;
        assert_eq!(ws_data.auditor.auditor_id, MANUSIFT_AUDITOR_ID);
        assert!(!ws_data.auditor.available);

        let submit_degrade = runtime_degrade
            .submit_experiment(
                RequestId::new("req_ms_submit_1")?,
                sample_submit_input("degrade_when_missing"),
            )
            .await;
        assert_eq!(submit_degrade.status, EnvelopeStatus::Degraded);
        assert!(submit_degrade.clone().into_bounded_json().len() <= MAX_ENVELOPE_BYTES);
        let submit_data = submit_degrade.data.ok_or("missing submit data")?;
        let audit = submit_data.audit_summary.ok_or("missing audit summary")?;
        assert_eq!(audit.auditor_id, MANUSIFT_AUDITOR_ID);
        assert_eq!(audit.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            audit.degraded_reason.as_deref(),
            Some(DEGRADED_BINARY_NOT_FOUND)
        );
        let finished = runtime_degrade
            .wait_for_experiment(&submit_data.exp_id)
            .await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);
        assert_eq!(executor_degrade.invocation_count(), 1);

        let store_block = Arc::new(InMemoryStore::new());
        let executor_block = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(7002)));
        let runtime_block = WorkerRuntime::new(
            Arc::clone(&store_block) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor_block) as Arc<dyn CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(ManuSiftAdapter::new(ManuSiftAdapterConfig::for_python(
                &missing_bin,
            ))),
            Arc::new(FakeClock::new(1_700_000_021_000)),
            make_worker_config(temp.path.clone(), true, 2_000)?,
        )?;

        let status_block = runtime_block
            .workspace_status(
                RequestId::new("req_ms_status_2")?,
                WorkspaceStatusInput::default(),
            )
            .await;
        assert_eq!(status_block.status, EnvelopeStatus::Degraded);

        let submit_block = runtime_block
            .submit_experiment(
                RequestId::new("req_ms_submit_2")?,
                sample_submit_input("block_when_required"),
            )
            .await;
        assert_eq!(submit_block.status, EnvelopeStatus::Error);
        assert!(submit_block.data.is_none());
        let err = submit_block
            .error
            .as_ref()
            .ok_or("expected structured error")?;
        assert_eq!(err.code, ErrorCode::AuditorUnavailable);
        assert_eq!(executor_block.invocation_count(), 0);
        assert_eq!(
            store_block
                .list_experiments(&WorkspaceId::new("lab_ws")?, 10)?
                .len(),
            0
        );
        assert!(submit_block.into_bounded_json().len() <= MAX_ENVELOPE_BYTES);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn worker_runtime_with_fake_worker_entry_handles_pass_and_fail_verdicts()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempDirGuard::new("runtime_fake_verdicts")?;
        let audit_tmp = temp.path.join("audit_tmp");
        std::fs::create_dir_all(&audit_tmp)?;

        let pass_fixture = temp.path.join("pass.json");
        std::fs::write(&pass_fixture, r#"{"ok":true,"result":{}}"#)?;
        let pass_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_pass_worker",
            Some(&pass_fixture),
            None,
            None,
            0,
        )?;

        let store_pass = Arc::new(InMemoryStore::new());
        let executor_pass = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"step=1 loss=0.11\n".to_vec())],
            Some(0),
            Some(7010),
        ));
        let runtime_pass = WorkerRuntime::new(
            Arc::clone(&store_pass) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor_pass) as Arc<dyn CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(ManuSiftAdapter::new(
                fake_script_config(&pass_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
            )),
            Arc::new(FakeClock::new(1_700_000_030_000)),
            make_worker_config(temp.path.clone(), true, 30_000)?,
        )?;

        let status_pass = runtime_pass
            .workspace_status(
                RequestId::new("req_ms_pass_status")?,
                WorkspaceStatusInput::default(),
            )
            .await;
        assert_eq!(status_pass.status, EnvelopeStatus::Ok);
        let ws_pass = status_pass.data.ok_or("missing workspace status")?;
        assert!(ws_pass.auditor.available);
        assert_eq!(ws_pass.auditor.auditor_id, MANUSIFT_AUDITOR_ID);

        let submit_pass = runtime_pass
            .submit_experiment(
                RequestId::new("req_ms_pass_submit")?,
                sample_submit_input("pass_audit"),
            )
            .await;
        assert_eq!(submit_pass.status, EnvelopeStatus::Ok);
        let pass_data = submit_pass.data.ok_or("missing pass data")?;
        let pass_finished = runtime_pass.wait_for_experiment(&pass_data.exp_id).await?;
        assert_eq!(pass_finished.status, ExperimentStatus::Succeeded);
        assert_eq!(executor_pass.invocation_count(), 1);

        let fail_fixture = temp.path.join("fail.json");
        std::fs::write(
            &fail_fixture,
            r#"{"ok":true,"result":{"escalations":[{"code":"DUP_FIG","blocking":true,"gate":"integrity","question":"duplicated figure region"}]}}"#,
        )?;
        let fail_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_fail_worker",
            Some(&fail_fixture),
            None,
            None,
            0,
        )?;

        let store_fail = Arc::new(InMemoryStore::new());
        let executor_fail = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(7011)));
        let runtime_fail = WorkerRuntime::new(
            Arc::clone(&store_fail) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor_fail) as Arc<dyn CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(ManuSiftAdapter::new(
                fake_script_config(&fail_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
            )),
            Arc::new(FakeClock::new(1_700_000_031_000)),
            make_worker_config(temp.path.clone(), true, 30_000)?,
        )?;

        let submit_fail = runtime_fail
            .submit_experiment(
                RequestId::new("req_ms_fail_submit")?,
                sample_submit_input("fail_audit"),
            )
            .await;
        assert_eq!(submit_fail.status, EnvelopeStatus::Degraded);
        let fail_data = submit_fail.data.ok_or("missing fail data")?;
        assert_eq!(fail_data.status, ExperimentStatus::Failed);
        assert_eq!(executor_fail.invocation_count(), 0);
        let fail_summary = fail_data.audit_summary.ok_or("missing fail summary")?;
        assert_eq!(fail_summary.verdict, AuditVerdict::Fail);
        assert_eq!(fail_summary.findings.len(), 1);
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn manusift_deduplicates_singular_plural_risk_flags_and_sorts_severity_before_clamping()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempDirGuard::new("dedup_and_sort")?;
        let audit_tmp = temp.path.join("audit_tmp");
        std::fs::create_dir_all(&audit_tmp)?;

        let dedup_json = r#"{
            "ok": true,
            "result": {
                "portability_hazards": [
                    {"kind": "hardcoded_path", "file": "models/attention.py", "line": 2, "detail": "hardcoded /scratch/lab/base_v2.pt"},
                    {"kind": "absolute_path", "file": "train.py", "line": 10, "detail": "absolute checkpoint path"}
                ],
                "undeclared_imports": ["einops"],
                "risk_flags": [
                    "no_lockfile",
                    "hardcoded_paths",
                    "absolute_paths",
                    "missing_dependency_manifest",
                    "undeclared_imports",
                    "unpinned_deps",
                    "unpinned_dep"
                ]
            }
        }"#;
        let dedup_fixture = temp.path.join("dedup_resp.json");
        std::fs::write(&dedup_fixture, dedup_json)?;
        let dedup_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_worker_dedup",
            Some(&dedup_fixture),
            None,
            None,
            0,
        )?;

        let adapter = ManuSiftAdapter::new(
            fake_script_config(&dedup_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let request = AuditRequest {
            workspace_root: temp.path.clone(),
            target_paths: vec![temp.path.clone()],
            mode: AuditMode::DeterministicStatic,
            timeout_ms: 30_000,
        };
        let summary = adapter.audit(&request).await?;
        assert_eq!(summary.verdict, AuditVerdict::Warn);
        let rule_ids: Vec<&str> = summary
            .findings
            .iter()
            .map(|f| f.rule_id.as_str())
            .collect();
        assert!(rule_ids.contains(&"portability.hardcoded_path"));
        assert!(!rule_ids.contains(&"risk_flag.hardcoded_paths"));
        assert!(rule_ids.contains(&"portability.absolute_path"));
        assert!(!rule_ids.contains(&"risk_flag.absolute_paths"));
        assert!(!rule_ids.contains(&"risk_flag.undeclared_imports"));
        assert!(rule_ids.contains(&"risk_flag.unpinned_deps"));
        assert!(!rule_ids.contains(&"risk_flag.unpinned_dep"));
        assert_eq!(
            rule_ids,
            vec![
                "portability.hardcoded_path",
                "portability.absolute_path",
                "dependency.undeclared_import",
                "risk_flag.unpinned_deps",
                "risk_flag.no_lockfile",
                "risk_flag.missing_dependency_manifest",
            ]
        );
        assert_eq!(summary.findings_total, 6);
        for pair in summary.findings.windows(2) {
            assert!(pair[0].severity >= pair[1].severity);
        }

        let mut escalations = Vec::new();
        for idx in 0..17u32 {
            escalations.push(format!(
                r#"{{"code":"NON_BLOCKING_{idx:02}","blocking":false,"gate":"repro","question":"warn {idx}"}}"#
            ));
        }
        escalations.push(
            r#"{"code":"LATE_CRITICAL_LEAKAGE","blocking":true,"gate":"integrity","question":"late blocking leakage"}"#
                .to_owned(),
        );
        let late_crit_json = format!(
            r#"{{
                "ok": true,
                "result": {{
                    "escalations": [{}],
                    "risk_flags": ["no_lockfile", "missing_dependency_manifest"]
                }}
            }}"#,
            escalations.join(",")
        );
        let late_crit_fixture = temp.path.join("late_crit_resp.json");
        std::fs::write(&late_crit_fixture, late_crit_json)?;
        let late_crit_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_worker_late_crit",
            Some(&late_crit_fixture),
            None,
            None,
            0,
        )?;

        let late_adapter = ManuSiftAdapter::new(
            fake_script_config(&late_crit_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let late_summary = late_adapter.audit(&request).await?;
        assert_eq!(late_summary.verdict, AuditVerdict::Fail);
        assert_eq!(late_summary.findings_total, 20);
        assert_eq!(late_summary.findings.len(), MAX_AUDIT_FINDINGS_INLINE);
        assert_eq!(late_summary.findings[0].severity, AuditSeverity::Critical);
        assert_eq!(late_summary.findings[0].rule_id, "LATE_CRITICAL_LEAKAGE");
        assert_eq!(late_summary.findings[1].rule_id, "NON_BLOCKING_00");
        assert_eq!(late_summary.findings[15].rule_id, "NON_BLOCKING_14");
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn manusift_consolidates_multi_imports_preserves_single_import_and_deduplicates_hazards()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempDirGuard::new("import_consolidation")?;
        let audit_tmp = temp.path.join("audit_tmp");
        std::fs::create_dir_all(&audit_tmp)?;
        let request = AuditRequest {
            workspace_root: temp.path.clone(),
            target_paths: vec![temp.path.clone()],
            mode: AuditMode::DeterministicStatic,
            timeout_ms: 30_000,
        };

        let single_json = r#"{
            "ok": true,
            "result": {
                "undeclared_imports": ["  einops ", "EINOPS", "einops"],
                "risk_flags": ["undeclared_imports"]
            }
        }"#;
        let single_fixture = temp.path.join("single_import.json");
        std::fs::write(&single_fixture, single_json)?;
        let single_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_worker_single_import",
            Some(&single_fixture),
            None,
            None,
            0,
        )?;
        let single_adapter = ManuSiftAdapter::new(
            fake_script_config(&single_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let single_summary = single_adapter.audit(&request).await?;
        assert_eq!(single_summary.verdict, AuditVerdict::Warn);
        assert_eq!(single_summary.findings_total, 1);
        assert_eq!(single_summary.findings.len(), 1);
        assert_eq!(
            single_summary.findings[0].rule_id,
            "dependency.undeclared_import"
        );
        assert_eq!(single_summary.findings[0].location, None);
        assert_eq!(
            single_summary.findings[0].summary,
            "undeclared import: einops"
        );

        let multi_json = r#"{
            "ok": true,
            "result": {
                "portability_hazards": [
                    {"kind": "hardcoded_path", "file": "train.py", "line": 17, "detail": "hardcoded /mnt/cluster/imagenet"},
                    {"kind": "hardcoded_path", "file": "train.py", "line": 17, "detail": "hardcoded /mnt/cluster/imagenet"},
                    {"kind": "hardcoded_path", "file": "train.py", "line": 17, "detail": "hardcoded /mnt/cluster/imagenet"}
                ],
                "undeclared_imports": [
                    "wandb", "accelerate", "albumentations", "bitsandbytes",
                    "datasets", "deepspeed", "diffusers", "einops",
                    "faiss", "hydra", "lightning", "omegaconf",
                    "optuna", "peft", "safetensors", "scipy",
                    "timm", "torchvision",
                    "  EINOPS  ", "TorchVision", "wandb", ""
                ],
                "notebook_audit": [
                    {"file": "exp.ipynb", "has_hazards": true},
                    {"file": "exp.ipynb", "has_hazards": true}
                ],
                "risk_flags": ["no_lockfile", "undeclared_imports", "hardcoded_paths"]
            }
        }"#;
        let multi_fixture = temp.path.join("multi_import.json");
        std::fs::write(&multi_fixture, multi_json)?;
        let multi_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_worker_multi_import",
            Some(&multi_fixture),
            None,
            None,
            0,
        )?;
        let multi_adapter = ManuSiftAdapter::new(
            fake_script_config(&multi_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let multi_summary = multi_adapter.audit(&request).await?;
        assert_eq!(multi_summary.verdict, AuditVerdict::Warn);
        assert!(multi_summary.findings.len() <= 5);
        assert_eq!(multi_summary.findings.len(), 4);
        assert_eq!(multi_summary.findings_total, 4);

        let import_findings: Vec<_> = multi_summary
            .findings
            .iter()
            .filter(|f| f.rule_id == "dependency.undeclared_import")
            .collect();
        assert_eq!(import_findings.len(), 1);
        let consolidated = import_findings[0];
        assert!(consolidated.location.is_none());
        assert!(consolidated.summary.len() <= 180);
        assert!(
            consolidated
                .summary
                .starts_with("undeclared imports (18): ")
        );
        assert!(consolidated.summary.contains("more"));

        let portability_findings: Vec<_> = multi_summary
            .findings
            .iter()
            .filter(|f| f.rule_id == "portability.hardcoded_path")
            .collect();
        assert_eq!(portability_findings.len(), 1);
        assert_eq!(
            portability_findings[0].location.as_deref(),
            Some("train.py:17")
        );

        let notebook_findings: Vec<_> = multi_summary
            .findings
            .iter()
            .filter(|f| f.rule_id == "notebook.state_hazard")
            .collect();
        assert_eq!(notebook_findings.len(), 1);
        assert_eq!(notebook_findings[0].location.as_deref(), Some("exp.ipynb"));

        assert!(
            multi_summary
                .findings
                .iter()
                .any(|f| f.rule_id == "risk_flag.no_lockfile")
        );
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn manusift_rolls_up_portability_hazards_per_kind_preventing_eviction_and_keeping_small_counts_unrolled()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempDirGuard::new("portability_rollup")?;
        let audit_tmp = temp.path.join("audit_tmp");
        std::fs::create_dir_all(&audit_tmp)?;
        let request = AuditRequest {
            workspace_root: temp.path.clone(),
            target_paths: vec![temp.path.clone()],
            mode: AuditMode::DeterministicStatic,
            timeout_ms: 30_000,
        };

        let mut hazards_24 = Vec::new();
        for idx in 0..12u32 {
            hazards_24.push(format!(
                r#"{{"kind":"hardcoded_path","file":"mod_{idx:02}.py","line":1,"detail":"hardcoded /mnt/cluster/user/dataset_shard_{idx:02}.tar"}}"#
            ));
            hazards_24.push(format!(
                r#"{{"kind":"hardcoded_path","file":"mod_{idx:02}.py","line":2,"detail":"hardcoded /home/researcher/checkpoints/stage_{idx:02}.pt"}}"#
            ));
        }
        let crowded_json = format!(
            r#"{{
                "ok": true,
                "result": {{
                    "portability_hazards": [{}],
                    "undeclared_imports": ["einops", "timm"],
                    "notebook_audit": [
                        {{"file": "eval.ipynb", "has_hazards": true}}
                    ],
                    "risk_flags": ["no_lockfile", "hardcoded_paths", "undeclared_imports"]
                }}
            }}"#,
            hazards_24.join(",")
        );
        let crowded_fixture = temp.path.join("crowded_portability.json");
        std::fs::write(&crowded_fixture, crowded_json)?;
        let crowded_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_worker_crowded_portability",
            Some(&crowded_fixture),
            None,
            None,
            0,
        )?;
        let crowded_adapter = ManuSiftAdapter::new(
            fake_script_config(&crowded_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let crowded_summary = crowded_adapter.audit(&request).await?;
        assert_eq!(crowded_summary.verdict, AuditVerdict::Warn);
        assert!(crowded_summary.findings.len() <= 8);
        assert_eq!(crowded_summary.findings.len(), 7);
        assert_eq!(crowded_summary.findings_total, 7);

        let serialized_audit_bytes = serde_json::to_string(&crowded_summary)?.len();
        assert!(serialized_audit_bytes <= 1_500);

        let port_findings: Vec<_> = crowded_summary
            .findings
            .iter()
            .filter(|f| f.rule_id == "portability.hardcoded_path")
            .collect();
        assert_eq!(port_findings.len(), 4);
        assert_eq!(port_findings[0].location.as_deref(), Some("mod_00.py:1"));
        assert_eq!(port_findings[1].location.as_deref(), Some("mod_00.py:2"));
        assert_eq!(port_findings[2].location.as_deref(), Some("mod_01.py:1"));
        assert!(port_findings[3].location.is_none());
        assert!(port_findings[3].summary.len() <= 160);
        assert!(
            port_findings[3]
                .summary
                .starts_with("+21 more hardcoded_path occurrences (e.g. mod_01.py:2")
        );

        assert!(
            crowded_summary
                .findings
                .iter()
                .any(|f| f.rule_id == "dependency.undeclared_import"
                    && f.summary.contains("einops")
                    && f.summary.contains("timm"))
        );
        assert!(
            crowded_summary
                .findings
                .iter()
                .any(|f| f.rule_id == "notebook.state_hazard"
                    && f.location.as_deref() == Some("eval.ipynb"))
        );
        assert!(
            crowded_summary
                .findings
                .iter()
                .any(|f| f.rule_id == "risk_flag.no_lockfile")
        );

        let exact_three_json = r#"{
            "ok": true,
            "result": {
                "portability_hazards": [
                    {"kind": "hardcoded_path", "file": "a.py", "line": 1, "detail": "path a"},
                    {"kind": "hardcoded_path", "file": "b.py", "line": 2, "detail": "path b"},
                    {"kind": "hardcoded_path", "file": "c.py", "line": 3, "detail": "path c"}
                ],
                "risk_flags": ["no_lockfile"]
            }
        }"#;
        let three_fixture = temp.path.join("three_portability.json");
        std::fs::write(&three_fixture, exact_three_json)?;
        let three_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_worker_three_portability",
            Some(&three_fixture),
            None,
            None,
            0,
        )?;
        let three_adapter = ManuSiftAdapter::new(
            fake_script_config(&three_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let three_summary = three_adapter.audit(&request).await?;
        let three_port: Vec<_> = three_summary
            .findings
            .iter()
            .filter(|f| f.rule_id == "portability.hardcoded_path")
            .collect();
        assert_eq!(three_port.len(), 3);
        assert_eq!(three_port[0].location.as_deref(), Some("a.py:1"));
        assert_eq!(three_port[1].location.as_deref(), Some("b.py:2"));
        assert_eq!(three_port[2].location.as_deref(), Some("c.py:3"));
        assert!(
            three_port
                .iter()
                .all(|f| !f.summary.starts_with('+') && f.location.is_some())
        );
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn manusift_rolls_up_twelve_dirty_notebooks_without_evicting_risk_flags()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempDirGuard::new("notebook_rollup")?;
        let audit_tmp = temp.path.join("audit_tmp");
        std::fs::create_dir_all(&audit_tmp)?;
        let request = AuditRequest {
            workspace_root: temp.path.clone(),
            target_paths: vec![temp.path.clone()],
            mode: AuditMode::DeterministicStatic,
            timeout_ms: 30_000,
        };

        let mut notebooks_12 = Vec::new();
        for idx in (0..12u32).rev() {
            notebooks_12.push(format!(
                r#"{{"file":"nb_{idx:02}.ipynb","has_hazards":true}}"#
            ));
        }
        notebooks_12.push(r#"{"file":"nb_00.ipynb","has_hazards":true}"#.to_owned());
        notebooks_12.push(r#"{"file":"clean.ipynb","has_hazards":false}"#.to_owned());

        let crowded_json = format!(
            r#"{{
                "ok": true,
                "result": {{
                    "portability_hazards": [
                        {{"kind": "hardcoded_path", "file": "train.py", "line": 2, "raw": "/home/alice/data"}}
                    ],
                    "undeclared_imports": ["einops"],
                    "notebook_audit": [{}],
                    "risk_flags": [
                        "hardcoded_paths",
                        "missing_dependency_manifest",
                        "no_lockfile",
                        "notebook_state_hazard",
                        "undeclared_imports"
                    ]
                }}
            }}"#,
            notebooks_12.join(",")
        );
        let crowded_fixture = temp.path.join("crowded_notebooks.json");
        std::fs::write(&crowded_fixture, crowded_json)?;
        let crowded_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_worker_crowded_notebooks",
            Some(&crowded_fixture),
            None,
            None,
            0,
        )?;
        let crowded_adapter = ManuSiftAdapter::new(
            fake_script_config(&crowded_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let crowded_summary = crowded_adapter.audit(&request).await?;
        assert_eq!(crowded_summary.verdict, AuditVerdict::Warn);
        assert_eq!(crowded_summary.findings.len(), 6);
        assert_eq!(crowded_summary.findings_total, 6);

        let nb_findings: Vec<_> = crowded_summary
            .findings
            .iter()
            .filter(|f| f.rule_id == "notebook.state_hazard")
            .collect();
        assert_eq!(nb_findings.len(), 2);
        assert!(nb_findings.len() <= 4);
        assert_eq!(nb_findings[0].location.as_deref(), Some("nb_00.ipynb"));
        assert_eq!(nb_findings[0].summary, "notebook hazard in nb_00.ipynb");
        assert!(nb_findings[1].location.is_none());
        assert!(nb_findings[1].summary.len() <= 140);
        assert!(
            nb_findings[1]
                .summary
                .starts_with("11 additional notebooks with state hazards (nb_01.ipynb")
        );

        assert!(
            crowded_summary
                .findings
                .iter()
                .any(|f| f.rule_id == "portability.hardcoded_path"
                    && f.location.as_deref() == Some("train.py:2"))
        );
        assert!(
            crowded_summary
                .findings
                .iter()
                .any(|f| f.rule_id == "dependency.undeclared_import"
                    && f.summary == "undeclared import: einops")
        );
        assert!(
            crowded_summary
                .findings
                .iter()
                .any(|f| f.rule_id == "risk_flag.missing_dependency_manifest")
        );
        assert!(
            crowded_summary
                .findings
                .iter()
                .any(|f| f.rule_id == "risk_flag.no_lockfile")
        );

        let serialized_compact = serde_json::to_string(&crowded_summary)?;
        assert!(
            serialized_compact.len() <= 950,
            "12-notebook AuditSummary exceeded 950 B budget: {} B ({serialized_compact})",
            serialized_compact.len()
        );
        let python_style_extra_spaces = serialized_compact
            .bytes()
            .filter(|&b| b == b',' || b == b':')
            .count();
        assert!(
            serialized_compact.len() + python_style_extra_spaces <= 950,
            "12-notebook AuditSummary with JSON spacing exceeded 950 B budget: {} B",
            serialized_compact.len() + python_style_extra_spaces
        );

        let exact_three_json = r#"{
            "ok": true,
            "result": {
                "notebook_audit": [
                    {"file": "c.ipynb", "has_hazards": true},
                    {"file": "a.ipynb", "has_hazards": true},
                    {"file": "b.ipynb", "has_hazards": true},
                    {"file": "clean.ipynb", "has_hazards": false}
                ],
                "risk_flags": ["no_lockfile", "notebook_state_hazard"]
            }
        }"#;
        let three_fixture = temp.path.join("three_notebooks.json");
        std::fs::write(&three_fixture, exact_three_json)?;
        let three_bin = create_fake_worker_entry_script(
            &temp.path,
            "fake_worker_three_notebooks",
            Some(&three_fixture),
            None,
            None,
            0,
        )?;
        let three_adapter = ManuSiftAdapter::new(
            fake_script_config(&three_bin, Vec::new()).with_temp_dir(audit_tmp.clone()),
        );
        let three_summary = three_adapter.audit(&request).await?;
        let three_nb: Vec<_> = three_summary
            .findings
            .iter()
            .filter(|f| f.rule_id == "notebook.state_hazard")
            .collect();
        assert_eq!(three_nb.len(), 3);
        assert_eq!(three_nb[0].location.as_deref(), Some("a.ipynb"));
        assert_eq!(three_nb[1].location.as_deref(), Some("b.ipynb"));
        assert_eq!(three_nb[2].location.as_deref(), Some("c.ipynb"));
        assert!(
            three_nb
                .iter()
                .all(|f| !f.summary.contains("additional") && f.location.is_some())
        );
        assert_eq!(count_dir_entries(&audit_tmp)?, 0);
        Ok::<(), Box<dyn Error>>(())
    })?
}
