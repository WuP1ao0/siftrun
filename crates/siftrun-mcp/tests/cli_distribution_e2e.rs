use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use siftrun_mcp::install::RULE_END_MARKER;
use siftrun_mcp::install::RULE_START_MARKER;

type SnapshotTree = BTreeMap<PathBuf, Option<Vec<u8>>>;

struct TempRoot {
    path: PathBuf,
}

impl TempRoot {
    fn new(label: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = std::env::temp_dir().join(format!(
            "siftrun_install_cli_e2e_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn collect_tree(
    base: &Path,
    dir: &Path,
    map: &mut BTreeMap<PathBuf, Option<Vec<u8>>>,
) -> Result<(), Box<dyn Error>> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let rel = path.strip_prefix(base)?.to_path_buf();
        if path.is_dir() {
            map.insert(rel, None);
            collect_tree(base, &path, map)?;
        } else {
            map.insert(rel, Some(fs::read(&path)?));
        }
    }
    Ok(())
}

fn snapshot_tree(root: &Path) -> Result<SnapshotTree, Box<dyn Error>> {
    let mut map = BTreeMap::new();
    collect_tree(root, root, &mut map)?;
    Ok(map)
}

fn run_cli(root: &Path, args: &[&str]) -> Result<Output, Box<dyn Error>> {
    let bin = env!("CARGO_BIN_EXE_siftrun-mcp");
    let output = Command::new(bin)
        .args(args)
        .env("USERPROFILE", root.join("home"))
        .env("HOME", root.join("home"))
        .env("APPDATA", root.join("appdata"))
        .env("LOCALAPPDATA", root.join("local_appdata"))
        .env("XDG_CONFIG_HOME", root.join("xdg"))
        .env("PI_CODING_AGENT_DIR", root.join("pi-agent"))
        .env("CLAUDE_CONFIG_DIR", root.join("claude-config"))
        .env("CODEX_HOME", root.join("codex"))
        .env_remove("SIFTRUN_WORKSPACE")
        .env_remove("SIFTRUN_CONFIG")
        .env_remove("SIFTRUN_AUDITOR_KIND")
        .env_remove("SIFTRUN_AUDITOR_BIN")
        .env_remove("SIFTRUN_AUDITOR_DIR")
        .output()?;
    Ok(output)
}

fn stderr_text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn help_and_version_exit_zero_with_empty_stdout() -> Result<(), Box<dyn Error>> {
    let root = TempRoot::new("help_version")?;

    let help = run_cli(root.path(), &["--help"])?;
    assert!(help.status.success());
    assert!(help.stdout.is_empty());
    let help_err = stderr_text(&help);
    assert!(help_err.contains("Usage:"));
    assert!(help_err.contains("install"));
    assert!(help_err.contains("uninstall"));
    assert!(help_err.contains("doctor"));

    let version = run_cli(root.path(), &["--version"])?;
    assert!(version.status.success());
    assert!(version.stdout.is_empty());
    assert!(stderr_text(&version).contains(&format!("siftrun-mcp {}", env!("CARGO_PKG_VERSION"))));

    let short_version = run_cli(root.path(), &["-V"])?;
    assert!(short_version.status.success());
    assert!(short_version.stdout.is_empty());
    Ok(())
}

#[test]
fn install_dry_run_only_pi_no_copy_writes_nothing_and_keeps_stdout_empty()
-> Result<(), Box<dyn Error>> {
    let root = TempRoot::new("install_dry_run")?;
    let before = snapshot_tree(root.path())?;

    let output = run_cli(
        root.path(),
        &["install", "--dry-run", "--only", "pi", "--no-copy"],
    )?;
    assert!(output.status.success(), "stderr: {}", stderr_text(&output));
    assert!(output.stdout.is_empty());
    let err = stderr_text(&output);
    assert!(err.contains("dry-run"));
    assert!(err.contains("[pi]"));
    assert_eq!(snapshot_tree(root.path())?, before);
    assert!(!root.path().join("pi-agent").exists());
    Ok(())
}

#[test]
fn doctor_reports_health_writes_zero_files_and_keeps_stdout_empty() -> Result<(), Box<dyn Error>> {
    let root = TempRoot::new("doctor")?;
    let workspace = root.path().join("workspace");
    fs::create_dir_all(&workspace)?;
    let before_workspace = snapshot_tree(&workspace)?;

    let output = run_cli(
        root.path(),
        &[
            "doctor",
            "--workspace",
            &workspace.to_string_lossy(),
            "--only",
            "pi,cursor",
        ],
    )?;
    assert!(output.status.success(), "stderr: {}", stderr_text(&output));
    assert!(output.stdout.is_empty());
    let err = stderr_text(&output);
    assert!(err.contains("binary:"));
    assert!(err.contains("workspace:"));
    assert!(err.contains("sqlite_wal:"));
    assert!(err.contains("client [pi]: not_detected"));
    assert!(err.contains("client [cursor]: not_detected"));
    assert!(err.contains("python_env:"));
    assert!(!err.contains("IndentationError"));
    assert!(err.contains("doctor: complete"));
    assert_eq!(snapshot_tree(&workspace)?, before_workspace);
    assert_eq!(fs::read_dir(&workspace)?.count(), 0);
    assert!(!root.path().join("pi-agent").exists());
    assert!(!root.path().join("claude-config").exists());
    assert!(!root.path().join("codex").exists());

    let missing = run_cli(
        root.path(),
        &[
            "doctor",
            "--workspace",
            &root.path().join("missing-workspace").to_string_lossy(),
        ],
    )?;
    assert!(!missing.status.success());
    assert!(missing.stdout.is_empty());
    Ok(())
}

#[test]
fn real_binary_install_then_uninstall_roundtrip_keeps_stdout_empty() -> Result<(), Box<dyn Error>> {
    let root = TempRoot::new("roundtrip")?;
    let workspace = root.path().join("workspace");
    fs::create_dir_all(&workspace)?;

    let install = run_cli(
        root.path(),
        &[
            "install",
            "--only",
            "pi",
            "--with-rules",
            "--no-copy",
            "--workspace",
            &workspace.to_string_lossy(),
        ],
    )?;
    assert!(
        install.status.success(),
        "stderr: {}",
        stderr_text(&install)
    );
    assert!(install.stdout.is_empty());

    let config_path = root.path().join("pi-agent").join("mcp.json");
    let rule_path = root.path().join("pi-agent").join("AGENTS.md");
    let config: Value = serde_json::from_str(&fs::read_to_string(&config_path)?)?;
    assert_eq!(config["mcpServers"]["siftrun"]["exposure"], json!("direct"));
    let rule_text = fs::read_to_string(&rule_path)?;
    assert!(rule_text.contains(RULE_START_MARKER));
    assert!(rule_text.contains(RULE_END_MARKER));

    let uninstall = run_cli(root.path(), &["uninstall", "--only", "pi"])?;
    assert!(
        uninstall.status.success(),
        "stderr: {}",
        stderr_text(&uninstall)
    );
    assert!(uninstall.stdout.is_empty());
    let config_after: Value = serde_json::from_str(&fs::read_to_string(&config_path)?)?;
    assert!(config_after["mcpServers"].get("siftrun").is_none());
    let rule_after = fs::read_to_string(&rule_path)?;
    assert!(!rule_after.contains(RULE_START_MARKER));
    assert!(!rule_after.contains(RULE_END_MARKER));
    Ok(())
}
