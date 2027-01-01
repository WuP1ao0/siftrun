use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};
use siftrun_store::SqliteExperimentStore;

use crate::{CRATE_VERSION, McpAppError};

pub const CLIENT_IDS: [&str; 8] = [
    "pi",
    "claude-code",
    "claude-desktop",
    "cursor",
    "codex",
    "antigravity",
    "opencode",
    "windsurf",
];

pub const RULE_START_MARKER: &str = "<!-- siftrun:start -->";
pub const RULE_END_MARKER: &str = "<!-- siftrun:end -->";

pub const RULE_BLOCK: &str = "<!-- siftrun:start -->\n\
## siftrun MCP workflow\n\
- Call `workspace_status(include_runtime_env=true)` once to discover workspace and runtime environment details.\n\
- Use `exp_submit(wait_secs=45)`, `exp_control`, and `log_and_metrics` for Python training, data-prep, eval, and test runs.\n\
- Keep lightweight shell commands only for quick read-only filesystem checks.\n\
<!-- siftrun:end -->";

const PYTHON_PROBE_SCRIPT: &str = concat!(
    "import json,sys\n",
    "d={'python':sys.version.split()[0],'torch':None,'cuda':None}\n",
    "try:\n",
    "    import torch\n",
    "    d['torch']=getattr(torch,'__version__',None)\n",
    "    d['cuda']=bool(torch.cuda.is_available())\n",
    "except Exception as e:\n",
    "    d['torch_error']=str(e)[:80]\n",
    "    pass\n",
    "print(json.dumps(d))\n",
);

const PYTHON_PROBE_TIMEOUT: Duration = Duration::from_millis(5000);
const PYTHON_PROBE_MAX_STDOUT_BYTES: u64 = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClientKind {
    Pi,
    ClaudeCode,
    ClaudeDesktop,
    Cursor,
    Codex,
    Antigravity,
    Opencode,
    Windsurf,
}

impl ClientKind {
    pub const ALL: [ClientKind; 8] = [
        ClientKind::Pi,
        ClientKind::ClaudeCode,
        ClientKind::ClaudeDesktop,
        ClientKind::Cursor,
        ClientKind::Codex,
        ClientKind::Antigravity,
        ClientKind::Opencode,
        ClientKind::Windsurf,
    ];

    pub fn id(self) -> &'static str {
        match self {
            ClientKind::Pi => "pi",
            ClientKind::ClaudeCode => "claude-code",
            ClientKind::ClaudeDesktop => "claude-desktop",
            ClientKind::Cursor => "cursor",
            ClientKind::Codex => "codex",
            ClientKind::Antigravity => "antigravity",
            ClientKind::Opencode => "opencode",
            ClientKind::Windsurf => "windsurf",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, McpAppError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pi" => Ok(ClientKind::Pi),
            "claude-code" => Ok(ClientKind::ClaudeCode),
            "claude-desktop" => Ok(ClientKind::ClaudeDesktop),
            "cursor" => Ok(ClientKind::Cursor),
            "codex" => Ok(ClientKind::Codex),
            "antigravity" => Ok(ClientKind::Antigravity),
            "opencode" => Ok(ClientKind::Opencode),
            "windsurf" => Ok(ClientKind::Windsurf),
            _ => Err(McpAppError::Cli(format!(
                "unknown client id '{raw}'; valid client ids: {}",
                CLIENT_IDS.join(", ")
            ))),
        }
    }
}

pub fn parse_only_list(raw: &str) -> Result<Vec<ClientKind>, McpAppError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(McpAppError::Cli(format!(
            "empty --only value; valid client ids: {}",
            CLIENT_IDS.join(", ")
        )));
    }
    let mut selected: Vec<ClientKind> = Vec::new();
    for segment in trimmed.split(',') {
        let token = segment.trim();
        if token.is_empty() {
            return Err(McpAppError::Cli(format!(
                "empty client id in --only value '{raw}'; valid client ids: {}",
                CLIENT_IDS.join(", ")
            )));
        }
        let kind = ClientKind::parse(token)?;
        if !selected.contains(&kind) {
            selected.push(kind);
        }
    }
    Ok(selected)
}

pub fn normalize_auditor_kind(raw: &str) -> Result<String, McpAppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "noop" => Ok("noop".to_owned()),
        "manusift" => Ok("manusift".to_owned()),
        _ => Err(McpAppError::Cli(format!(
            "invalid --auditor-kind '{raw}': expected 'noop' or 'manusift'"
        ))),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InstallOptions {
    pub dry_run: bool,
    pub with_rules: bool,
    pub only: Option<Vec<ClientKind>>,
    pub install_dir: Option<PathBuf>,
    pub no_copy: bool,
    pub workspace: Option<PathBuf>,
    pub auditor_kind: Option<String>,
    pub auditor_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UninstallOptions {
    pub dry_run: bool,
    pub only: Option<Vec<ClientKind>>,
    pub install_dir: Option<PathBuf>,
    pub remove_binary: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DoctorOptions {
    pub workspace: Option<PathBuf>,
    pub auditor_dir: Option<PathBuf>,
    pub only: Option<Vec<ClientKind>>,
}

#[derive(Debug, PartialEq, Eq)]
enum ProbeProcessOutcome {
    Output(Vec<u8>),
    TimedOut,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HomePaths {
    pub user_profile: PathBuf,
    pub appdata: PathBuf,
    pub local_appdata: PathBuf,
    pub xdg_config: PathBuf,
    pub pi_agent_home: PathBuf,
    pub claude_json_dir: PathBuf,
    pub claude_config_dir: PathBuf,
    pub codex_home: PathBuf,
    pub cursor_home: PathBuf,
    pub antigravity_home: PathBuf,
    pub opencode_home: PathBuf,
    pub windsurf_home: PathBuf,
}

impl HomePaths {
    pub fn from_env() -> Self {
        let user_profile = if cfg!(windows) {
            env_path("USERPROFILE").or_else(|| env_path("HOME"))
        } else {
            env_path("HOME").or_else(|| env_path("USERPROFILE"))
        }
        .unwrap_or_else(|| PathBuf::from("."));
        let xdg_config =
            env_path("XDG_CONFIG_HOME").unwrap_or_else(|| user_profile.join(".config"));
        let appdata = env_path("APPDATA").unwrap_or_else(|| {
            if cfg!(windows) {
                user_profile.join("AppData").join("Roaming")
            } else {
                xdg_config.clone()
            }
        });
        let local_appdata = env_path("LOCALAPPDATA").unwrap_or_else(|| {
            if cfg!(windows) {
                user_profile.join("AppData").join("Local")
            } else {
                xdg_config.clone()
            }
        });
        let pi_agent_home = env_path("PI_CODING_AGENT_DIR")
            .unwrap_or_else(|| user_profile.join(".pi").join("agent"));
        let claude_env = env_path("CLAUDE_CONFIG_DIR");
        let claude_config_dir = claude_env
            .clone()
            .unwrap_or_else(|| user_profile.join(".claude"));
        let claude_json_dir = claude_env.unwrap_or_else(|| user_profile.clone());
        let codex_home = env_path("CODEX_HOME").unwrap_or_else(|| user_profile.join(".codex"));
        let cursor_home = user_profile.join(".cursor");
        let antigravity_home = user_profile.join(".gemini");
        let opencode_home = xdg_config.join("opencode");
        let windsurf_home = user_profile.join(".codeium").join("windsurf");
        Self {
            user_profile,
            appdata,
            local_appdata,
            xdg_config,
            pi_agent_home,
            claude_json_dir,
            claude_config_dir,
            codex_home,
            cursor_home,
            antigravity_home,
            opencode_home,
            windsurf_home,
        }
    }

    pub fn from_root(root: &Path) -> Self {
        let user_profile = root.join("home");
        let appdata = root.join("appdata");
        let local_appdata = root.join("local_appdata");
        let xdg_config = user_profile.join(".config");
        Self {
            pi_agent_home: user_profile.join(".pi").join("agent"),
            claude_json_dir: user_profile.clone(),
            claude_config_dir: user_profile.join(".claude"),
            codex_home: user_profile.join(".codex"),
            cursor_home: user_profile.join(".cursor"),
            antigravity_home: user_profile.join(".gemini"),
            opencode_home: xdg_config.join("opencode"),
            windsurf_home: user_profile.join(".codeium").join("windsurf"),
            user_profile,
            appdata,
            local_appdata,
            xdg_config,
        }
    }

    pub fn default_install_dir(&self) -> PathBuf {
        if cfg!(windows) {
            self.local_appdata.join("siftrun")
        } else {
            self.user_profile.join(".local").join("bin")
        }
    }

    fn claude_desktop_dir(&self) -> PathBuf {
        if cfg!(target_os = "windows") {
            self.appdata.join("Claude")
        } else if cfg!(target_os = "macos") {
            self.user_profile
                .join("Library")
                .join("Application Support")
                .join("Claude")
        } else {
            self.xdg_config.join("Claude")
        }
    }
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

pub fn binary_name() -> &'static str {
    if cfg!(windows) {
        "siftrun-mcp.exe"
    } else {
        "siftrun-mcp"
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfigFormat {
    JsonMcpServers,
    JsonOpencode,
    TomlCodex,
}

#[derive(Debug, Clone)]
struct ClientSpec {
    kind: ClientKind,
    config_file: PathBuf,
    rule_file: Option<PathBuf>,
    format: ConfigFormat,
    detect_dir: PathBuf,
}

impl ClientSpec {
    fn is_detected(&self) -> bool {
        self.config_file.is_file() || self.detect_dir.is_dir()
    }
}

fn client_spec(kind: ClientKind, paths: &HomePaths) -> ClientSpec {
    match kind {
        ClientKind::Pi => ClientSpec {
            kind,
            config_file: paths.pi_agent_home.join("mcp.json"),
            rule_file: Some(paths.pi_agent_home.join("AGENTS.md")),
            format: ConfigFormat::JsonMcpServers,
            detect_dir: paths.pi_agent_home.clone(),
        },
        ClientKind::ClaudeCode => ClientSpec {
            kind,
            config_file: paths.claude_json_dir.join(".claude.json"),
            rule_file: Some(paths.claude_config_dir.join("CLAUDE.md")),
            format: ConfigFormat::JsonMcpServers,
            detect_dir: paths.claude_config_dir.clone(),
        },
        ClientKind::ClaudeDesktop => {
            let dir = paths.claude_desktop_dir();
            ClientSpec {
                kind,
                config_file: dir.join("claude_desktop_config.json"),
                rule_file: None,
                format: ConfigFormat::JsonMcpServers,
                detect_dir: dir,
            }
        }
        ClientKind::Cursor => ClientSpec {
            kind,
            config_file: paths.cursor_home.join("mcp.json"),
            rule_file: Some(paths.cursor_home.join("rules").join("siftrun.mdc")),
            format: ConfigFormat::JsonMcpServers,
            detect_dir: paths.cursor_home.clone(),
        },
        ClientKind::Codex => ClientSpec {
            kind,
            config_file: paths.codex_home.join("config.toml"),
            rule_file: Some(paths.codex_home.join("AGENTS.md")),
            format: ConfigFormat::TomlCodex,
            detect_dir: paths.codex_home.clone(),
        },
        ClientKind::Antigravity => {
            let dir = paths.antigravity_home.join("antigravity");
            ClientSpec {
                kind,
                config_file: dir.join("mcp_config.json"),
                rule_file: Some(paths.antigravity_home.join("GEMINI.md")),
                format: ConfigFormat::JsonMcpServers,
                detect_dir: dir,
            }
        }
        ClientKind::Opencode => ClientSpec {
            kind,
            config_file: paths.opencode_home.join("opencode.json"),
            rule_file: None,
            format: ConfigFormat::JsonOpencode,
            detect_dir: paths.opencode_home.clone(),
        },
        ClientKind::Windsurf => ClientSpec {
            kind,
            config_file: paths.windsurf_home.join("mcp_config.json"),
            rule_file: None,
            format: ConfigFormat::JsonMcpServers,
            detect_dir: paths.windsurf_home.clone(),
        },
    }
}

fn select_clients(paths: &HomePaths, only: Option<&[ClientKind]>) -> Vec<ClientSpec> {
    match only {
        Some(ids) => ids.iter().map(|kind| client_spec(*kind, paths)).collect(),
        None => ClientKind::ALL
            .iter()
            .map(|kind| client_spec(*kind, paths))
            .filter(ClientSpec::is_detected)
            .collect(),
    }
}

fn absolute_path(path: &Path) -> Result<PathBuf, McpAppError> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir()?.join(path))
    }
}

fn same_file_path(left: &Path, right: &Path) -> bool {
    let left_resolved = match std::fs::canonicalize(left) {
        Ok(path) => path,
        Err(_) => match absolute_path(left) {
            Ok(path) => path,
            Err(_) => left.to_path_buf(),
        },
    };
    let right_resolved = match std::fs::canonicalize(right) {
        Ok(path) => path,
        Err(_) => match absolute_path(right) {
            Ok(path) => path,
            Err(_) => right.to_path_buf(),
        },
    };
    if cfg!(windows) {
        left_resolved
            .to_string_lossy()
            .eq_ignore_ascii_case(&right_resolved.to_string_lossy())
    } else {
        left_resolved == right_resolved
    }
}

fn backup_path_for(path: &Path) -> PathBuf {
    let mut name = match path.file_name() {
        Some(value) => value.to_os_string(),
        None => OsString::new(),
    };
    name.push(".siftrun.bak");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

fn create_unique_temp_sibling(target: &Path) -> Result<(PathBuf, std::fs::File), McpAppError> {
    let file_name = target.file_name().ok_or_else(|| {
        McpAppError::Config(format!("invalid target file path: {}", target.display()))
    })?;
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut last_error: Option<std::io::Error> = None;
    for attempt in 0u32..64 {
        let mut temp_name = OsString::from(".");
        temp_name.push(file_name);
        temp_name.push(format!(".siftrun-tmp-{pid}-{nanos}-{attempt}"));
        let temp_path = target.with_file_name(temp_name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
        {
            Ok(file) => return Ok((temp_path, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                last_error = Some(err);
            }
            Err(err) => return Err(McpAppError::Io(err)),
        }
    }
    Err(McpAppError::Io(last_error.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique temporary file",
        )
    })))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), McpAppError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let (temp_path, mut file) = create_unique_temp_sibling(path)?;
    if let Err(err) = file.write_all(bytes).and_then(|()| file.flush()) {
        drop(file);
        let _ = std::fs::remove_file(&temp_path);
        return Err(McpAppError::Io(err));
    }
    drop(file);
    if let Err(err) = std::fs::rename(&temp_path, path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(McpAppError::Io(err));
    }
    Ok(())
}

fn copy_binary_atomic(source: &Path, target: &Path) -> Result<(), McpAppError> {
    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let (temp_path, mut temp_file) = create_unique_temp_sibling(target)?;
    let mut source_file = match std::fs::File::open(source) {
        Ok(file) => file,
        Err(err) => {
            drop(temp_file);
            let _ = std::fs::remove_file(&temp_path);
            return Err(McpAppError::Io(err));
        }
    };
    if let Err(err) =
        std::io::copy(&mut source_file, &mut temp_file).and_then(|_| temp_file.flush())
    {
        drop(source_file);
        drop(temp_file);
        let _ = std::fs::remove_file(&temp_path);
        return Err(McpAppError::Io(err));
    }
    drop(source_file);
    drop(temp_file);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(err) =
            std::fs::set_permissions(&temp_path, std::fs::Permissions::from_mode(0o755))
        {
            let _ = std::fs::remove_file(&temp_path);
            return Err(McpAppError::Io(err));
        }
    }
    if let Err(err) = std::fs::rename(&temp_path, target) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(McpAppError::Io(err));
    }
    Ok(())
}

fn read_config_text(path: &Path) -> Result<Option<String>, McpAppError> {
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(path)?;
    let text = String::from_utf8(bytes).map_err(|err| {
        McpAppError::Config(format!(
            "config file {} is not valid UTF-8: {err}",
            path.display()
        ))
    })?;
    let stripped = match text.strip_prefix('\u{feff}') {
        Some(rest) => rest.to_owned(),
        None => text,
    };
    Ok(Some(stripped))
}

fn read_rule_text(path: &Path) -> Result<Option<String>, McpAppError> {
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(path)?;
    let text = String::from_utf8(bytes).map_err(|err| {
        McpAppError::Config(format!(
            "rule file {} is not valid UTF-8: {err}",
            path.display()
        ))
    })?;
    Ok(Some(text))
}

fn existing_bytes(path: &Path) -> Result<Option<Vec<u8>>, McpAppError> {
    if path.is_file() {
        Ok(Some(std::fs::read(path)?))
    } else {
        Ok(None)
    }
}

fn parse_json_object(raw: Option<&str>, path: &Path) -> Result<Value, McpAppError> {
    match raw {
        None => Ok(Value::Object(Map::new())),
        Some(text) => {
            if text.trim().is_empty() {
                return Ok(Value::Object(Map::new()));
            }
            let value: Value = serde_json::from_str(text).map_err(|err| {
                McpAppError::Config(format!(
                    "failed to parse JSON config {}: {err}",
                    path.display()
                ))
            })?;
            if !value.is_object() {
                return Err(McpAppError::Config(format!(
                    "JSON config {} must contain a top-level object",
                    path.display()
                )));
            }
            Ok(value)
        }
    }
}

fn ensure_json_map<'a>(
    root: &'a mut Value,
    key: &str,
    path: &Path,
) -> Result<&'a mut Map<String, Value>, McpAppError> {
    let object = root.as_object_mut().ok_or_else(|| {
        McpAppError::Config(format!(
            "JSON config {} must contain a top-level object",
            path.display()
        ))
    })?;
    let entry = object
        .entry(key.to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    entry.as_object_mut().ok_or_else(|| {
        McpAppError::Config(format!(
            "JSON config {} field '{key}' must be an object",
            path.display()
        ))
    })
}

fn parse_toml_table(raw: Option<&str>, path: &Path) -> Result<toml::Table, McpAppError> {
    match raw {
        None => Ok(toml::Table::new()),
        Some(text) => {
            if text.trim().is_empty() {
                return Ok(toml::Table::new());
            }
            text.parse::<toml::Table>().map_err(|err| {
                McpAppError::Config(format!(
                    "failed to parse TOML config {}: {err}",
                    path.display()
                ))
            })
        }
    }
}

fn ensure_toml_table<'a>(
    table: &'a mut toml::Table,
    key: &str,
    path: &Path,
) -> Result<&'a mut toml::Table, McpAppError> {
    let needs_insert = match table.get(key) {
        Some(toml::Value::Table(_)) => false,
        Some(_) => {
            return Err(McpAppError::Config(format!(
                "TOML config {} field '{key}' must be a table",
                path.display()
            )));
        }
        None => true,
    };
    if needs_insert {
        table.insert(key.to_owned(), toml::Value::Table(toml::Table::new()));
    }
    match table.get_mut(key) {
        Some(toml::Value::Table(inner)) => Ok(inner),
        _ => Err(McpAppError::Config(format!(
            "TOML config {} field '{key}' must be a table",
            path.display()
        ))),
    }
}

fn quote_toml_key(key: &str) -> String {
    let bare = !key.is_empty()
        && key
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-');
    if bare {
        key.to_owned()
    } else {
        match serde_json::to_string(key) {
            Ok(quoted) => quoted,
            Err(_) => "\"\"".to_owned(),
        }
    }
}

fn format_toml_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    let rendered = format!("{value}");
    if rendered.contains('.') || rendered.contains('e') || rendered.contains('E') {
        rendered
    } else {
        format!("{rendered}.0")
    }
}

fn format_toml_inline(value: &toml::Value) -> String {
    match value {
        toml::Value::String(text) => match serde_json::to_string(text) {
            Ok(quoted) => quoted,
            Err(_) => "\"\"".to_owned(),
        },
        toml::Value::Integer(number) => number.to_string(),
        toml::Value::Float(number) => format_toml_float(*number),
        toml::Value::Boolean(flag) => flag.to_string(),
        toml::Value::Datetime(datetime) => datetime.to_string(),
        toml::Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(format_toml_inline).collect();
            format!("[{}]", parts.join(", "))
        }
        toml::Value::Table(table) => {
            let parts: Vec<String> = table
                .iter()
                .map(|(key, item)| {
                    format!("{} = {}", quote_toml_key(key), format_toml_inline(item))
                })
                .collect();
            format!("{{ {} }}", parts.join(", "))
        }
    }
}

fn emit_toml_table(table: &toml::Table, prefix: &[String], out: &mut String) {
    let mut scalars: Vec<(&String, &toml::Value)> = Vec::new();
    let mut nested: Vec<(&String, &toml::Table)> = Vec::new();
    for (key, value) in table {
        match value {
            toml::Value::Table(child) => nested.push((key, child)),
            other => scalars.push((key, other)),
        }
    }
    if !prefix.is_empty() && (!scalars.is_empty() || nested.is_empty()) {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push('[');
        let path_parts: Vec<String> = prefix.iter().map(|part| quote_toml_key(part)).collect();
        out.push_str(&path_parts.join("."));
        out.push_str("]\n");
    }
    for (key, value) in scalars {
        out.push_str(&quote_toml_key(key));
        out.push_str(" = ");
        out.push_str(&format_toml_inline(value));
        out.push('\n');
    }
    for (key, child) in nested {
        let mut next_prefix = prefix.to_vec();
        next_prefix.push(key.clone());
        emit_toml_table(child, &next_prefix, out);
    }
}

fn serialize_toml_table(table: &toml::Table) -> String {
    let mut out = String::new();
    emit_toml_table(table, &[], &mut out);
    out
}

struct ServerEntrySpec<'a> {
    command: &'a str,
    args: &'a [String],
}

fn render_install_config(
    spec: &ClientSpec,
    raw: Option<&str>,
    entry: &ServerEntrySpec<'_>,
) -> Result<String, McpAppError> {
    match spec.format {
        ConfigFormat::JsonMcpServers => {
            let mut root = parse_json_object(raw, &spec.config_file)?;
            let servers = ensure_json_map(&mut root, "mcpServers", &spec.config_file)?;
            let mut object = Map::new();
            object.insert(
                "command".to_owned(),
                Value::String(entry.command.to_owned()),
            );
            object.insert(
                "args".to_owned(),
                Value::Array(
                    entry
                        .args
                        .iter()
                        .map(|arg| Value::String(arg.clone()))
                        .collect(),
                ),
            );
            if spec.kind == ClientKind::Pi {
                object.insert("exposure".to_owned(), Value::String("direct".to_owned()));
            }
            servers.insert("siftrun".to_owned(), Value::Object(object));
            let mut rendered = serde_json::to_string_pretty(&root).map_err(|err| {
                McpAppError::Config(format!("failed to serialize JSON config: {err}"))
            })?;
            rendered.push('\n');
            Ok(rendered)
        }
        ConfigFormat::JsonOpencode => {
            let mut root = parse_json_object(raw, &spec.config_file)?;
            let mcp = ensure_json_map(&mut root, "mcp", &spec.config_file)?;
            let mut command: Vec<Value> = Vec::with_capacity(entry.args.len() + 1);
            command.push(Value::String(entry.command.to_owned()));
            for arg in entry.args {
                command.push(Value::String(arg.clone()));
            }
            let value = json!({
                "type": "local",
                "command": command,
                "enabled": true,
            });
            mcp.insert("siftrun".to_owned(), value);
            let mut rendered = serde_json::to_string_pretty(&root).map_err(|err| {
                McpAppError::Config(format!("failed to serialize JSON config: {err}"))
            })?;
            rendered.push('\n');
            Ok(rendered)
        }
        ConfigFormat::TomlCodex => {
            let mut table = parse_toml_table(raw, &spec.config_file)?;
            let mcp_servers = ensure_toml_table(&mut table, "mcp_servers", &spec.config_file)?;
            let mut entry_table = toml::Table::new();
            entry_table.insert(
                "command".to_owned(),
                toml::Value::String(entry.command.to_owned()),
            );
            entry_table.insert(
                "args".to_owned(),
                toml::Value::Array(
                    entry
                        .args
                        .iter()
                        .map(|arg| toml::Value::String(arg.clone()))
                        .collect(),
                ),
            );
            mcp_servers.insert("siftrun".to_owned(), toml::Value::Table(entry_table));
            let mut rendered = serialize_toml_table(&table);
            if !rendered.ends_with('\n') {
                rendered.push('\n');
            }
            Ok(rendered)
        }
    }
}

fn render_uninstall_config(
    spec: &ClientSpec,
    raw: Option<&str>,
) -> Result<Option<String>, McpAppError> {
    match spec.format {
        ConfigFormat::JsonMcpServers | ConfigFormat::JsonOpencode => {
            let Some(text) = raw else {
                return Ok(None);
            };
            let mut root = parse_json_object(Some(text), &spec.config_file)?;
            let parent_key = if spec.format == ConfigFormat::JsonOpencode {
                "mcp"
            } else {
                "mcpServers"
            };
            let Some(parent) = root.get_mut(parent_key) else {
                return Ok(None);
            };
            let Some(parent_object) = parent.as_object_mut() else {
                return Err(McpAppError::Config(format!(
                    "JSON config {} field '{parent_key}' must be an object",
                    spec.config_file.display()
                )));
            };
            if parent_object.remove("siftrun").is_none() {
                return Ok(None);
            }
            let mut rendered = serde_json::to_string_pretty(&root).map_err(|err| {
                McpAppError::Config(format!("failed to serialize JSON config: {err}"))
            })?;
            rendered.push('\n');
            Ok(Some(rendered))
        }
        ConfigFormat::TomlCodex => {
            let Some(text) = raw else {
                return Ok(None);
            };
            let mut table = parse_toml_table(Some(text), &spec.config_file)?;
            let removed = match table.get_mut("mcp_servers") {
                Some(toml::Value::Table(mcp_servers)) => mcp_servers.remove("siftrun").is_some(),
                _ => false,
            };
            if !removed {
                return Ok(None);
            }
            let mut rendered = serialize_toml_table(&table);
            if !rendered.ends_with('\n') {
                rendered.push('\n');
            }
            Ok(Some(rendered))
        }
    }
}

enum MarkerStatus {
    Absent,
    Complete { start: usize, end: usize },
    Incomplete,
}

fn collect_marker_positions(text: &str, marker: &str) -> Vec<(usize, usize)> {
    let mut positions: Vec<(usize, usize)> = Vec::new();
    let mut cursor = 0usize;
    while let Some(relative) = text[cursor..].find(marker) {
        let start = cursor + relative;
        let end = start + marker.len();
        positions.push((start, end));
        cursor = end;
    }
    positions
}

fn locate_markers(text: &str) -> MarkerStatus {
    let starts = collect_marker_positions(text, RULE_START_MARKER);
    let ends = collect_marker_positions(text, RULE_END_MARKER);
    match (starts.as_slice(), ends.as_slice()) {
        ([], []) => MarkerStatus::Absent,
        ([(start, start_end)], [(end_start, end)]) if start_end <= end_start => {
            MarkerStatus::Complete {
                start: *start,
                end: *end,
            }
        }
        _ => MarkerStatus::Incomplete,
    }
}

fn upsert_rule_text(existing: Option<&str>, path: &Path) -> Result<String, McpAppError> {
    let Some(text) = existing else {
        return Ok(format!("{RULE_BLOCK}\n"));
    };
    match locate_markers(text) {
        MarkerStatus::Complete { start, end } => {
            let mut out = String::with_capacity(text.len() + RULE_BLOCK.len());
            out.push_str(&text[..start]);
            out.push_str(RULE_BLOCK);
            out.push_str(&text[end..]);
            Ok(out)
        }
        MarkerStatus::Absent => {
            if text.trim().is_empty() {
                Ok(format!("{RULE_BLOCK}\n"))
            } else {
                let mut out = text.to_owned();
                if !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str(RULE_BLOCK);
                out.push('\n');
                Ok(out)
            }
        }
        MarkerStatus::Incomplete => Err(McpAppError::Config(format!(
            "rule file {} has an unmatched siftrun marker; refusing to modify it",
            path.display()
        ))),
    }
}

struct StripRuleOutcome {
    content: String,
    changed: bool,
    warning: Option<String>,
}

fn strip_rule_text(text: &str, path: &Path) -> StripRuleOutcome {
    match locate_markers(text) {
        MarkerStatus::Absent => StripRuleOutcome {
            content: text.to_owned(),
            changed: false,
            warning: None,
        },
        MarkerStatus::Incomplete => StripRuleOutcome {
            content: text.to_owned(),
            changed: false,
            warning: Some(format!(
                "warning: rule file {} has an unmatched siftrun marker; left unchanged",
                path.display()
            )),
        },
        MarkerStatus::Complete { start, end } => {
            let line_start = start == 0 || text[..start].ends_with('\n');
            let mut content = String::with_capacity(text.len());
            content.push_str(&text[..start]);
            content.push_str(&text[end..]);
            if line_start {
                let bytes = content.as_bytes();
                if bytes.get(start) == Some(&b'\r') && bytes.get(start + 1) == Some(&b'\n') {
                    content.replace_range(start..start + 2, "");
                } else if bytes.get(start) == Some(&b'\n') {
                    content.remove(start);
                }
            }
            StripRuleOutcome {
                content,
                changed: true,
                warning: None,
            }
        }
    }
}

struct ConfigEdit {
    client: ClientKind,
    path: PathBuf,
    original: Option<Vec<u8>>,
    new_content: String,
    changed: bool,
}

struct RuleEdit {
    client: ClientKind,
    path: PathBuf,
    new_content: String,
    changed: bool,
}

fn apply_config_edits(
    edits: &[ConfigEdit],
    dry_run: bool,
    lines: &mut Vec<String>,
) -> Result<(), McpAppError> {
    for edit in edits {
        if !edit.changed {
            if dry_run {
                lines.push(format!(
                    "dry-run: config [{}] already up to date {}",
                    edit.client.id(),
                    edit.path.display()
                ));
            }
            continue;
        }
        let existed = edit.original.is_some();
        if existed {
            let backup = backup_path_for(&edit.path);
            if !backup.exists() {
                if dry_run {
                    lines.push(format!("dry-run: would create backup {}", backup.display()));
                } else {
                    std::fs::copy(&edit.path, &backup)?;
                    lines.push(format!("backup: {}", backup.display()));
                }
            }
        }
        if dry_run {
            let verb = if existed { "update" } else { "create" };
            lines.push(format!(
                "dry-run: would {verb} config [{}] {}",
                edit.client.id(),
                edit.path.display()
            ));
        } else {
            write_atomic(&edit.path, edit.new_content.as_bytes())?;
            let verb = if existed { "updated" } else { "created" };
            lines.push(format!(
                "{verb} config [{}] {}",
                edit.client.id(),
                edit.path.display()
            ));
        }
    }
    Ok(())
}

fn apply_rule_edits(
    edits: &[RuleEdit],
    dry_run: bool,
    lines: &mut Vec<String>,
) -> Result<(), McpAppError> {
    for edit in edits {
        if !edit.changed {
            if dry_run {
                lines.push(format!(
                    "dry-run: rules [{}] already up to date {}",
                    edit.client.id(),
                    edit.path.display()
                ));
            }
            continue;
        }
        if dry_run {
            lines.push(format!(
                "dry-run: would write rules [{}] {}",
                edit.client.id(),
                edit.path.display()
            ));
        } else {
            write_atomic(&edit.path, edit.new_content.as_bytes())?;
            lines.push(format!(
                "updated rules [{}] {}",
                edit.client.id(),
                edit.path.display()
            ));
        }
    }
    Ok(())
}

fn build_server_args(
    options: &InstallOptions,
    auditor_kind: Option<&str>,
) -> Result<Vec<String>, McpAppError> {
    let mut args: Vec<String> = Vec::new();
    if let Some(workspace) = &options.workspace {
        args.push("--workspace".to_owned());
        args.push(absolute_path(workspace)?.to_string_lossy().into_owned());
    }
    if let Some(kind) = auditor_kind {
        args.push("--auditor-kind".to_owned());
        args.push(kind.to_owned());
    }
    if let Some(dir) = &options.auditor_dir {
        args.push("--auditor-dir".to_owned());
        args.push(absolute_path(dir)?.to_string_lossy().into_owned());
    }
    Ok(args)
}

pub fn run_install(
    source_exe: &Path,
    paths: &HomePaths,
    options: &InstallOptions,
) -> Result<Vec<String>, McpAppError> {
    let auditor_kind = match &options.auditor_kind {
        Some(raw) => Some(normalize_auditor_kind(raw)?),
        None => None,
    };
    let server_args = build_server_args(options, auditor_kind.as_deref())?;
    let source_abs = absolute_path(source_exe)?;
    let install_dir = match &options.install_dir {
        Some(dir) => absolute_path(dir)?,
        None => absolute_path(&paths.default_install_dir())?,
    };
    let target_bin = install_dir.join(binary_name());
    let same_path = same_file_path(&source_abs, &target_bin);
    let registered_command = if options.no_copy {
        source_abs.clone()
    } else {
        target_bin.clone()
    };
    let need_copy = !options.no_copy && !same_path;
    if need_copy && !source_abs.is_file() {
        return Err(McpAppError::Config(format!(
            "source binary not found: {}",
            source_abs.display()
        )));
    }

    let selected = select_clients(paths, options.only.as_deref());
    let mut config_edits: Vec<ConfigEdit> = Vec::new();
    let mut rule_edits: Vec<RuleEdit> = Vec::new();
    let registered_command_text = registered_command.to_string_lossy().into_owned();
    let entry = ServerEntrySpec {
        command: &registered_command_text,
        args: &server_args,
    };
    for spec in &selected {
        let original = existing_bytes(&spec.config_file)?;
        let raw = read_config_text(&spec.config_file)?;
        let new_content = render_install_config(spec, raw.as_deref(), &entry)?;
        let changed = original.as_deref() != Some(new_content.as_bytes());
        config_edits.push(ConfigEdit {
            client: spec.kind,
            path: spec.config_file.clone(),
            original,
            new_content,
            changed,
        });
        if options.with_rules
            && let Some(rule_path) = &spec.rule_file
        {
            let rule_original = existing_bytes(rule_path)?;
            let rule_raw = read_rule_text(rule_path)?;
            let new_rule = upsert_rule_text(rule_raw.as_deref(), rule_path)?;
            let changed_rule = rule_original.as_deref() != Some(new_rule.as_bytes());
            rule_edits.push(RuleEdit {
                client: spec.kind,
                path: rule_path.clone(),
                new_content: new_rule,
                changed: changed_rule,
            });
        }
    }

    let mut lines: Vec<String> = Vec::new();
    lines.push(if options.dry_run {
        "siftrun-mcp install (dry-run): no filesystem changes will be made".to_owned()
    } else {
        "siftrun-mcp install".to_owned()
    });

    if options.no_copy {
        if options.dry_run {
            lines.push(format!(
                "dry-run: no-copy register {}",
                registered_command.display()
            ));
        } else {
            lines.push(format!(
                "no-copy: registering {} in place",
                registered_command.display()
            ));
        }
    } else if same_path {
        if options.dry_run {
            lines.push(format!(
                "dry-run: skip binary copy (source already at {})",
                target_bin.display()
            ));
        } else {
            lines.push(format!(
                "binary already at {} (copy skipped)",
                target_bin.display()
            ));
        }
    } else if options.dry_run {
        lines.push(format!(
            "dry-run: would copy binary {} -> {}",
            source_abs.display(),
            target_bin.display()
        ));
    } else {
        copy_binary_atomic(&source_abs, &target_bin)?;
        lines.push(format!(
            "copied binary {} -> {}",
            source_abs.display(),
            target_bin.display()
        ));
    }

    if selected.is_empty() {
        lines.push("no matching AI coding clients detected".to_owned());
    }

    apply_config_edits(&config_edits, options.dry_run, &mut lines)?;
    apply_rule_edits(&rule_edits, options.dry_run, &mut lines)?;

    lines.push(if options.dry_run {
        "dry-run complete: no filesystem changes were made".to_owned()
    } else {
        "install complete".to_owned()
    });
    Ok(lines)
}

pub fn run_uninstall(
    paths: &HomePaths,
    options: &UninstallOptions,
) -> Result<Vec<String>, McpAppError> {
    let selected = select_clients(paths, options.only.as_deref());
    let mut config_edits: Vec<ConfigEdit> = Vec::new();
    let mut rule_edits: Vec<RuleEdit> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    for spec in &selected {
        if spec.config_file.is_file() {
            let original = existing_bytes(&spec.config_file)?;
            let raw = read_config_text(&spec.config_file)?;
            if let Some(new_content) = render_uninstall_config(spec, raw.as_deref())? {
                let changed = original.as_deref() != Some(new_content.as_bytes());
                if changed {
                    config_edits.push(ConfigEdit {
                        client: spec.kind,
                        path: spec.config_file.clone(),
                        original,
                        new_content,
                        changed,
                    });
                }
            }
        }
        if let Some(rule_path) = &spec.rule_file
            && rule_path.is_file()
        {
            let rule_original = existing_bytes(rule_path)?;
            let rule_raw = read_rule_text(rule_path)?;
            if let Some(text) = rule_raw.as_deref() {
                let outcome = strip_rule_text(text, rule_path);
                if let Some(warning) = outcome.warning {
                    warnings.push(warning);
                } else if outcome.changed {
                    let changed = rule_original.as_deref() != Some(outcome.content.as_bytes());
                    if changed {
                        rule_edits.push(RuleEdit {
                            client: spec.kind,
                            path: rule_path.clone(),
                            new_content: outcome.content,
                            changed,
                        });
                    }
                }
            }
        }
    }

    let install_dir = match &options.install_dir {
        Some(dir) => absolute_path(dir)?,
        None => absolute_path(&paths.default_install_dir())?,
    };
    let target_bin = install_dir.join(binary_name());
    let mut remove_binary_planned = false;
    if options.remove_binary && target_bin.is_file() {
        let running_exe = std::env::current_exe().ok();
        let is_running = running_exe
            .as_deref()
            .is_some_and(|exe| same_file_path(exe, &target_bin));
        if is_running {
            warnings.push(format!(
                "warning: refusing to remove running executable {}",
                target_bin.display()
            ));
        } else {
            remove_binary_planned = true;
        }
    }

    let mut lines: Vec<String> = Vec::new();
    lines.push(if options.dry_run {
        "siftrun-mcp uninstall (dry-run): no filesystem changes will be made".to_owned()
    } else {
        "siftrun-mcp uninstall".to_owned()
    });

    apply_config_edits(&config_edits, options.dry_run, &mut lines)?;
    apply_rule_edits(&rule_edits, options.dry_run, &mut lines)?;
    for warning in warnings {
        lines.push(warning);
    }

    if options.remove_binary {
        if remove_binary_planned {
            if options.dry_run {
                lines.push(format!(
                    "dry-run: would remove binary {}",
                    target_bin.display()
                ));
            } else {
                std::fs::remove_file(&target_bin)?;
                lines.push(format!("removed binary {}", target_bin.display()));
            }
        } else if options.dry_run && target_bin.is_file() {
            lines.push(format!(
                "dry-run: would keep binary {} (running executable)",
                target_bin.display()
            ));
        } else if !target_bin.is_file() {
            lines.push(format!(
                "binary not present at {} (nothing to remove)",
                target_bin.display()
            ));
        }
    }

    lines.push(if options.dry_run {
        "dry-run complete: no filesystem changes were made".to_owned()
    } else {
        "uninstall complete".to_owned()
    });
    Ok(lines)
}

fn config_has_siftrun(spec: &ClientSpec) -> Result<bool, McpAppError> {
    if !spec.config_file.is_file() {
        return Ok(false);
    }
    let raw = read_config_text(&spec.config_file)?;
    let Some(text) = raw.as_deref() else {
        return Ok(false);
    };
    match spec.format {
        ConfigFormat::JsonMcpServers | ConfigFormat::JsonOpencode => {
            let root = parse_json_object(Some(text), &spec.config_file)?;
            let parent_key = if spec.format == ConfigFormat::JsonOpencode {
                "mcp"
            } else {
                "mcpServers"
            };
            let present = root
                .get(parent_key)
                .and_then(Value::as_object)
                .and_then(|object| object.get("siftrun"))
                .is_some();
            Ok(present)
        }
        ConfigFormat::TomlCodex => {
            let table = parse_toml_table(Some(text), &spec.config_file)?;
            let present = match table.get("mcp_servers") {
                Some(toml::Value::Table(mcp_servers)) => mcp_servers.contains_key("siftrun"),
                _ => false,
            };
            Ok(present)
        }
    }
}

struct ProbeDir {
    path: PathBuf,
}

impl ProbeDir {
    fn create(label: &str) -> Result<Self, McpAppError> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "siftrun_doctor_{label}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for ProbeDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn parse_python_probe(raw: &str, interpreter: &str) -> Option<String> {
    let line = raw.lines().rev().find(|item| !item.trim().is_empty())?;
    let value: Value = serde_json::from_str(line.trim()).ok()?;
    let python = value
        .get("python")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let torch = value
        .get("torch")
        .and_then(Value::as_str)
        .unwrap_or("missing");
    let cuda = match value.get("cuda").and_then(Value::as_bool) {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unknown",
    };
    Some(format!(
        "python_env: interpreter={interpreter} python={python} torch={torch} cuda={cuda}"
    ))
}

fn read_bounded_pipe<R: Read>(mut pipe: R, limit: u64) -> Vec<u8> {
    let mut buffer: Vec<u8> = Vec::new();
    let mut bounded = pipe.by_ref().take(limit);
    let _ = bounded.read_to_end(&mut buffer);
    buffer
}

fn run_probe_script(interpreter: &str, script: &str, timeout: Duration) -> ProbeProcessOutcome {
    let spawned = Command::new(interpreter)
        .arg("-c")
        .arg(script)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn();
    let Ok(mut child) = spawned else {
        return ProbeProcessOutcome::Failed;
    };
    let Some(pipe) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return ProbeProcessOutcome::Failed;
    };
    let (sender, receiver) = mpsc::channel::<Vec<u8>>();
    std::thread::spawn(move || {
        let bytes = read_bounded_pipe(pipe, PYTHON_PROBE_MAX_STDOUT_BYTES);
        let _ = sender.send(bytes);
    });
    let deadline = Instant::now() + timeout;
    let mut child_done = false;
    let mut output: Option<Vec<u8>> = None;
    let mut timed_out = false;
    loop {
        if Instant::now() >= deadline {
            timed_out = true;
            break;
        }
        if !child_done {
            match child.try_wait() {
                Ok(Some(_)) => child_done = true,
                Ok(None) => {}
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return ProbeProcessOutcome::Failed;
                }
            }
        }
        if child_done && output.is_some() {
            break;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            timed_out = true;
            break;
        }
        let wait = if child_done {
            remaining
        } else {
            remaining.min(Duration::from_millis(20))
        };
        match receiver.recv_timeout(wait) {
            Ok(bytes) => output = Some(bytes),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                if output.is_none() {
                    output = Some(Vec::new());
                }
            }
        }
    }
    if timed_out {
        let _ = child.kill();
        let _ = child.wait();
        return ProbeProcessOutcome::TimedOut;
    }
    match output {
        Some(bytes) => ProbeProcessOutcome::Output(bytes),
        None => ProbeProcessOutcome::Failed,
    }
}

fn probe_python_environment() -> String {
    let candidates: &[&str] = if cfg!(windows) {
        &["python", "python3", "py"]
    } else {
        &["python3", "python"]
    };
    for interpreter in candidates {
        match run_probe_script(interpreter, PYTHON_PROBE_SCRIPT, PYTHON_PROBE_TIMEOUT) {
            ProbeProcessOutcome::Output(bytes) => {
                let stdout = String::from_utf8_lossy(&bytes);
                if let Some(summary) = parse_python_probe(&stdout, interpreter) {
                    return summary;
                }
            }
            ProbeProcessOutcome::TimedOut => {
                return format!(
                    "python_env: degraded (probe timed out after {}ms using {interpreter})",
                    PYTHON_PROBE_TIMEOUT.as_millis()
                );
            }
            ProbeProcessOutcome::Failed => {}
        }
    }
    "python_env: degraded (python not found)".to_owned()
}

pub fn run_doctor(
    current_exe: &Path,
    paths: &HomePaths,
    options: &DoctorOptions,
) -> Result<Vec<String>, McpAppError> {
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!("siftrun-mcp doctor ({})", CRATE_VERSION));
    lines.push(format!(
        "binary: path={} exists={} version={CRATE_VERSION}",
        current_exe.display(),
        current_exe.is_file()
    ));

    let workspace = match &options.workspace {
        Some(path) => absolute_path(path)?,
        None => std::env::current_dir()?,
    };
    let metadata = std::fs::metadata(&workspace).map_err(|err| {
        McpAppError::Config(format!(
            "workspace path is not accessible: {} ({err})",
            workspace.display()
        ))
    })?;
    if !metadata.is_dir() {
        return Err(McpAppError::Config(format!(
            "workspace path is not a directory: {}",
            workspace.display()
        )));
    }
    let readable = std::fs::read_dir(&workspace).is_ok();
    let writable = !metadata.permissions().readonly();
    lines.push(format!(
        "workspace: path={} exists=yes is_dir=yes readable={} writable={}",
        workspace.display(),
        readable,
        writable
    ));

    match ProbeDir::create("wal") {
        Ok(probe_dir) => {
            let db_path = probe_dir.path.join("probe.sqlite");
            let check = SqliteExperimentStore::open(&db_path);
            let detail = match check {
                Ok(store) => {
                    drop(store);
                    "ok".to_owned()
                }
                Err(err) => format!("warn ({err})"),
            };
            drop(probe_dir);
            lines.push(format!("sqlite_wal: temp_probe={detail}"));
        }
        Err(err) => lines.push(format!("sqlite_wal: warn (temp probe dir failed: {err})")),
    }

    let clients: Vec<ClientSpec> = match &options.only {
        Some(ids) => ids.iter().map(|kind| client_spec(*kind, paths)).collect(),
        None => ClientKind::ALL
            .iter()
            .map(|kind| client_spec(*kind, paths))
            .collect(),
    };
    for spec in &clients {
        if !spec.is_detected() {
            lines.push(format!(
                "client [{}]: not_detected {}",
                spec.kind.id(),
                spec.config_file.display()
            ));
            continue;
        }
        match config_has_siftrun(spec) {
            Ok(true) => lines.push(format!(
                "client [{}]: configured {}",
                spec.kind.id(),
                spec.config_file.display()
            )),
            Ok(false) => lines.push(format!(
                "client [{}]: detected_not_configured {}",
                spec.kind.id(),
                spec.config_file.display()
            )),
            Err(err) => {
                lines.push(format!(
                    "client [{}]: detected_not_configured {} (warning: {err})",
                    spec.kind.id(),
                    spec.config_file.display()
                ));
            }
        }
    }

    if let Some(auditor_dir) = &options.auditor_dir {
        let dir = absolute_path(auditor_dir)?;
        if !dir.exists() {
            lines.push(format!(
                "manusift: not_ready dir={} (missing)",
                dir.display()
            ));
        } else if !dir.is_dir() {
            lines.push(format!(
                "manusift: not_ready dir={} (not a directory)",
                dir.display()
            ));
        } else {
            let module_dir = dir.join("manusift_runtime");
            let src_module_dir = dir.join("src").join("manusift_runtime");
            let has_module = module_dir.is_dir() || src_module_dir.is_dir();
            lines.push(format!(
                "manusift: dir={} ready={} module=manusift_runtime.worker_entry",
                dir.display(),
                has_module
            ));
        }
    }

    lines.push(probe_python_environment());
    lines.push("doctor: complete".to_owned());
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::fs;

    use super::*;

    type SnapshotTree = BTreeMap<PathBuf, Option<Vec<u8>>>;

    struct TempRoot {
        path: PathBuf,
    }

    impl TempRoot {
        fn new(label: &str) -> Result<Self, Box<dyn Error>> {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let path = std::env::temp_dir().join(format!(
                "siftrun_install_unit_{label}_{}_{nanos}",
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

    fn read_json(path: &Path) -> Result<Value, Box<dyn Error>> {
        let text = fs::read_to_string(path)?;
        Ok(serde_json::from_str(&text)?)
    }

    fn read_text(path: &Path) -> Result<String, Box<dyn Error>> {
        Ok(fs::read_to_string(path)?)
    }

    fn write_file(path: &Path, content: &[u8]) -> Result<(), Box<dyn Error>> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, content)?;
        Ok(())
    }

    fn create_fake_binary(root: &Path) -> Result<PathBuf, Box<dyn Error>> {
        let source = root.join("source-bin").join(binary_name());
        write_file(&source, b"fake-binary-payload")?;
        Ok(source)
    }

    fn seed_all_clients(paths: &HomePaths) -> Result<(), Box<dyn Error>> {
        let pi_cfg = json!({
            "theme": "dark",
            "mcpServers": {
                "other": { "command": "other-pi", "args": ["--keep"] }
            }
        });
        let mut pi_bytes = vec![0xEF, 0xBB, 0xBF];
        pi_bytes.extend_from_slice(serde_json::to_string_pretty(&pi_cfg)?.as_bytes());
        pi_bytes.push(b'\n');
        write_file(&paths.pi_agent_home.join("mcp.json"), &pi_bytes)?;
        write_file(&paths.pi_agent_home.join("AGENTS.md"), b"pi user rules\n")?;

        write_file(
            &paths.claude_json_dir.join(".claude.json"),
            br#"{"mcpServers":{"other":{"command":"other-claude","args":[]}}}"#,
        )?;
        write_file(
            &paths.claude_config_dir.join("CLAUDE.md"),
            b"claude user rules\n",
        )?;

        let desktop_dir = paths.claude_desktop_dir();
        write_file(
            &desktop_dir.join("claude_desktop_config.json"),
            br#"{"mcpServers":{"other":{"command":"other-desktop"}}}"#,
        )?;

        write_file(
            &paths.cursor_home.join("mcp.json"),
            br#"{"mcpServers":{"other":{"command":"other-cursor"}}}"#,
        )?;
        write_file(
            &paths.cursor_home.join("rules").join("siftrun.mdc"),
            b"cursor user rules\n",
        )?;

        write_file(
            &paths.codex_home.join("config.toml"),
            b"[model]\nname = \"demo\"\n\n[mcp_servers.other]\ncommand = \"other-codex\"\nargs = [\"--keep\"]\n",
        )?;
        write_file(&paths.codex_home.join("AGENTS.md"), b"codex user rules\n")?;

        let antigravity_dir = paths.antigravity_home.join("antigravity");
        write_file(
            &antigravity_dir.join("mcp_config.json"),
            br#"{"mcpServers":{"other":{"command":"other-antigravity"}}}"#,
        )?;
        write_file(
            &paths.antigravity_home.join("GEMINI.md"),
            b"antigravity user rules\n",
        )?;

        write_file(
            &paths.opencode_home.join("opencode.json"),
            br#"{"theme":"dark","mcp":{"other":{"type":"local","command":["other-opencode"],"enabled":true}}}"#,
        )?;

        write_file(
            &paths.windsurf_home.join("mcp_config.json"),
            br#"{"mcpServers":{"other":{"command":"other-windsurf"}}}"#,
        )?;
        Ok(())
    }

    fn full_install_options(root: &Path) -> InstallOptions {
        InstallOptions {
            dry_run: false,
            with_rules: true,
            only: None,
            install_dir: Some(root.join("install-bin")),
            no_copy: false,
            workspace: Some(root.join("workspace")),
            auditor_kind: Some("manusift".to_owned()),
            auditor_dir: Some(root.join("manusift")),
        }
    }

    fn expected_args(options: &InstallOptions) -> Vec<String> {
        let mut args = Vec::new();
        if let Some(workspace) = &options.workspace {
            args.push("--workspace".to_owned());
            args.push(workspace.to_string_lossy().into_owned());
        }
        if let Some(kind) = &options.auditor_kind {
            args.push("--auditor-kind".to_owned());
            args.push(kind.clone());
        }
        if let Some(dir) = &options.auditor_dir {
            args.push("--auditor-dir".to_owned());
            args.push(dir.to_string_lossy().into_owned());
        }
        args
    }

    fn assert_rule_has_block(path: &Path, user_rules: &str) -> Result<(), Box<dyn Error>> {
        let text = read_text(path)?;
        assert_eq!(text.matches(RULE_START_MARKER).count(), 1);
        assert_eq!(text.matches(RULE_END_MARKER).count(), 1);
        assert!(text.starts_with(user_rules));
        assert!(text.contains("workspace_status(include_runtime_env=true)"));
        assert!(text.contains("exp_submit(wait_secs=45)"));
        assert!(text.contains("exp_control"));
        assert!(text.contains("log_and_metrics"));
        Ok(())
    }

    #[test]
    fn dry_run_install_and_uninstall_make_zero_disk_writes() -> Result<(), Box<dyn Error>> {
        let root = TempRoot::new("dry_run")?;
        let paths = HomePaths::from_root(root.path());
        seed_all_clients(&paths)?;
        let source = create_fake_binary(root.path())?;
        let before = snapshot_tree(root.path())?;

        let install_opts = InstallOptions {
            dry_run: true,
            ..full_install_options(root.path())
        };
        let lines = run_install(&source, &paths, &install_opts)?;
        assert!(lines.iter().any(|line| line.contains("dry-run")));
        assert!(lines.iter().any(|line| line.contains("[pi]")));
        assert_eq!(snapshot_tree(root.path())?, before);

        let uninstall_opts = UninstallOptions {
            dry_run: true,
            only: None,
            install_dir: Some(root.path().join("install-bin")),
            remove_binary: true,
        };
        let lines = run_uninstall(&paths, &uninstall_opts)?;
        assert!(lines.iter().any(|line| line.contains("dry-run")));
        assert_eq!(snapshot_tree(root.path())?, before);
        Ok(())
    }

    #[test]
    fn install_configures_all_eight_clients_preserves_data_and_is_idempotent()
    -> Result<(), Box<dyn Error>> {
        let root = TempRoot::new("install_all")?;
        let paths = HomePaths::from_root(root.path());
        seed_all_clients(&paths)?;
        let source = create_fake_binary(root.path())?;
        let options = full_install_options(root.path());
        let target = root.path().join("install-bin").join(binary_name());
        let args = expected_args(&options);

        let lines = run_install(&source, &paths, &options)?;
        assert!(lines.iter().any(|line| line.contains("install complete")));
        assert_eq!(read_text(&target)?, "fake-binary-payload");

        let pi_bytes = fs::read(paths.pi_agent_home.join("mcp.json"))?;
        assert!(!pi_bytes.starts_with(&[0xEF, 0xBB, 0xBF]));
        let pi = read_json(&paths.pi_agent_home.join("mcp.json"))?;
        assert_eq!(pi["theme"], json!("dark"));
        assert_eq!(pi["mcpServers"]["other"]["command"], json!("other-pi"));
        assert_eq!(
            pi["mcpServers"]["siftrun"]["command"],
            json!(target.to_string_lossy())
        );
        assert_eq!(pi["mcpServers"]["siftrun"]["args"], json!(args));
        assert_eq!(pi["mcpServers"]["siftrun"]["exposure"], json!("direct"));

        let claude = read_json(&paths.claude_json_dir.join(".claude.json"))?;
        assert_eq!(
            claude["mcpServers"]["siftrun"]["command"],
            json!(target.to_string_lossy())
        );
        assert_eq!(claude["mcpServers"]["siftrun"]["args"], json!(args));
        assert!(claude["mcpServers"]["siftrun"].get("exposure").is_none());
        assert_eq!(
            claude["mcpServers"]["other"]["command"],
            json!("other-claude")
        );

        let desktop = paths
            .claude_desktop_dir()
            .join("claude_desktop_config.json");
        let desktop_json = read_json(&desktop)?;
        assert_eq!(
            desktop_json["mcpServers"]["other"]["command"],
            json!("other-desktop")
        );
        assert_eq!(
            desktop_json["mcpServers"]["siftrun"]["command"],
            json!(target.to_string_lossy())
        );

        let cursor = read_json(&paths.cursor_home.join("mcp.json"))?;
        assert_eq!(
            cursor["mcpServers"]["other"]["command"],
            json!("other-cursor")
        );
        assert_eq!(
            cursor["mcpServers"]["siftrun"]["command"],
            json!(target.to_string_lossy())
        );

        let codex_text = read_text(&paths.codex_home.join("config.toml"))?;
        let codex = codex_text.parse::<toml::Table>()?;
        assert_eq!(
            codex.get("model"),
            Some(&toml::Value::Table({
                let mut table = toml::Table::new();
                table.insert("name".to_owned(), toml::Value::String("demo".to_owned()));
                table
            }))
        );
        let Some(toml::Value::Table(mcp_servers)) = codex.get("mcp_servers") else {
            return Err("missing codex mcp_servers table".into());
        };
        let Some(toml::Value::Table(other)) = mcp_servers.get("other") else {
            return Err("missing codex unrelated server".into());
        };
        assert_eq!(
            other.get("command"),
            Some(&toml::Value::String("other-codex".to_owned()))
        );
        let Some(toml::Value::Table(siftrun_entry)) = mcp_servers.get("siftrun") else {
            return Err("missing codex siftrun table".into());
        };
        assert_eq!(
            siftrun_entry.get("command"),
            Some(&toml::Value::String(target.to_string_lossy().into_owned()))
        );
        let expected_toml_args: Vec<toml::Value> = args
            .iter()
            .map(|arg| toml::Value::String(arg.clone()))
            .collect();
        assert_eq!(
            siftrun_entry.get("args"),
            Some(&toml::Value::Array(expected_toml_args))
        );

        let antigravity = paths
            .antigravity_home
            .join("antigravity")
            .join("mcp_config.json");
        let antigravity_json = read_json(&antigravity)?;
        assert_eq!(
            antigravity_json["mcpServers"]["other"]["command"],
            json!("other-antigravity")
        );
        assert_eq!(
            antigravity_json["mcpServers"]["siftrun"]["command"],
            json!(target.to_string_lossy())
        );

        let opencode = read_json(&paths.opencode_home.join("opencode.json"))?;
        assert_eq!(opencode["theme"], json!("dark"));
        assert_eq!(opencode["mcp"]["other"]["type"], json!("local"));
        assert_eq!(opencode["mcp"]["siftrun"]["type"], json!("local"));
        assert_eq!(opencode["mcp"]["siftrun"]["enabled"], json!(true));
        let mut opencode_command = vec![json!(target.to_string_lossy())];
        opencode_command.extend(args.iter().map(|arg| json!(arg)));
        assert_eq!(
            opencode["mcp"]["siftrun"]["command"],
            json!(opencode_command)
        );

        let windsurf = read_json(&paths.windsurf_home.join("mcp_config.json"))?;
        assert_eq!(
            windsurf["mcpServers"]["other"]["command"],
            json!("other-windsurf")
        );
        assert_eq!(
            windsurf["mcpServers"]["siftrun"]["command"],
            json!(target.to_string_lossy())
        );

        let pi_backup = fs::read(paths.pi_agent_home.join("mcp.json.siftrun.bak"))?;
        assert!(pi_backup.starts_with(&[0xEF, 0xBB, 0xBF]));
        assert!(String::from_utf8_lossy(&pi_backup).contains("other-pi"));
        assert!(
            paths
                .claude_json_dir
                .join(".claude.json.siftrun.bak")
                .is_file()
        );
        assert!(
            desktop
                .with_file_name("claude_desktop_config.json.siftrun.bak")
                .is_file()
        );
        assert!(paths.cursor_home.join("mcp.json.siftrun.bak").is_file());
        assert!(paths.codex_home.join("config.toml.siftrun.bak").is_file());
        assert!(
            antigravity
                .with_file_name("mcp_config.json.siftrun.bak")
                .is_file()
        );
        assert!(
            paths
                .opencode_home
                .join("opencode.json.siftrun.bak")
                .is_file()
        );
        assert!(
            paths
                .windsurf_home
                .join("mcp_config.json.siftrun.bak")
                .is_file()
        );

        assert_rule_has_block(&paths.pi_agent_home.join("AGENTS.md"), "pi user rules\n")?;
        assert_rule_has_block(
            &paths.claude_config_dir.join("CLAUDE.md"),
            "claude user rules\n",
        )?;
        assert_rule_has_block(
            &paths.cursor_home.join("rules").join("siftrun.mdc"),
            "cursor user rules\n",
        )?;
        assert_rule_has_block(&paths.codex_home.join("AGENTS.md"), "codex user rules\n")?;
        assert_rule_has_block(
            &paths.antigravity_home.join("GEMINI.md"),
            "antigravity user rules\n",
        )?;

        let after_first = snapshot_tree(root.path())?;
        let second_lines = run_install(&source, &paths, &options)?;
        assert!(
            second_lines
                .iter()
                .any(|line| line.contains("install complete"))
        );
        assert_eq!(snapshot_tree(root.path())?, after_first);
        Ok(())
    }

    #[test]
    fn install_self_copy_to_same_path_is_idempotent_noop() -> Result<(), Box<dyn Error>> {
        let root = TempRoot::new("self_copy")?;
        let paths = HomePaths::from_root(root.path());
        let install_dir = root.path().join("bin");
        let source = install_dir.join(binary_name());
        write_file(&source, b"already-installed-binary")?;
        let options = InstallOptions {
            dry_run: false,
            with_rules: false,
            only: Some(vec![ClientKind::Pi]),
            install_dir: Some(install_dir.clone()),
            no_copy: false,
            workspace: None,
            auditor_kind: None,
            auditor_dir: None,
        };
        let lines = run_install(&source, &paths, &options)?;
        assert!(lines.iter().any(|line| line.contains("copy skipped")));
        assert_eq!(read_text(&source)?, "already-installed-binary");
        let entries: Vec<PathBuf> = fs::read_dir(&install_dir)?
            .filter_map(|entry| entry.ok().map(|item| item.path()))
            .collect();
        assert_eq!(entries.len(), 1);
        let pi = read_json(&paths.pi_agent_home.join("mcp.json"))?;
        assert_eq!(
            pi["mcpServers"]["siftrun"]["command"],
            json!(source.to_string_lossy())
        );
        Ok(())
    }

    #[test]
    fn uninstall_removes_only_siftrun_and_preserves_user_content() -> Result<(), Box<dyn Error>> {
        let root = TempRoot::new("uninstall")?;
        let paths = HomePaths::from_root(root.path());
        seed_all_clients(&paths)?;
        let source = create_fake_binary(root.path())?;
        let options = full_install_options(root.path());
        let target = root.path().join("install-bin").join(binary_name());
        run_install(&source, &paths, &options)?;
        assert!(target.is_file());

        let before_dry = snapshot_tree(root.path())?;
        let dry_opts = UninstallOptions {
            dry_run: true,
            only: None,
            install_dir: Some(root.path().join("install-bin")),
            remove_binary: true,
        };
        run_uninstall(&paths, &dry_opts)?;
        assert_eq!(snapshot_tree(root.path())?, before_dry);
        assert!(target.is_file());

        let uninstall_opts = UninstallOptions {
            dry_run: false,
            only: None,
            install_dir: Some(root.path().join("install-bin")),
            remove_binary: true,
        };
        let lines = run_uninstall(&paths, &uninstall_opts)?;
        assert!(lines.iter().any(|line| line.contains("uninstall complete")));
        assert!(!target.exists());

        let pi = read_json(&paths.pi_agent_home.join("mcp.json"))?;
        assert_eq!(pi["theme"], json!("dark"));
        assert_eq!(pi["mcpServers"]["other"]["command"], json!("other-pi"));
        assert!(pi["mcpServers"].get("siftrun").is_none());
        let claude = read_json(&paths.claude_json_dir.join(".claude.json"))?;
        assert_eq!(
            claude["mcpServers"]["other"]["command"],
            json!("other-claude")
        );
        assert!(claude["mcpServers"].get("siftrun").is_none());
        let desktop = read_json(
            &paths
                .claude_desktop_dir()
                .join("claude_desktop_config.json"),
        )?;
        assert_eq!(
            desktop["mcpServers"]["other"]["command"],
            json!("other-desktop")
        );
        assert!(desktop["mcpServers"].get("siftrun").is_none());
        let cursor = read_json(&paths.cursor_home.join("mcp.json"))?;
        assert_eq!(
            cursor["mcpServers"]["other"]["command"],
            json!("other-cursor")
        );
        assert!(cursor["mcpServers"].get("siftrun").is_none());
        let codex_text = read_text(&paths.codex_home.join("config.toml"))?;
        let codex = codex_text.parse::<toml::Table>()?;
        assert!(codex.contains_key("model"));
        let Some(toml::Value::Table(mcp_servers)) = codex.get("mcp_servers") else {
            return Err("missing codex mcp_servers table after uninstall".into());
        };
        assert!(mcp_servers.contains_key("other"));
        assert!(!mcp_servers.contains_key("siftrun"));
        let antigravity = read_json(
            &paths
                .antigravity_home
                .join("antigravity")
                .join("mcp_config.json"),
        )?;
        assert_eq!(
            antigravity["mcpServers"]["other"]["command"],
            json!("other-antigravity")
        );
        assert!(antigravity["mcpServers"].get("siftrun").is_none());
        let opencode = read_json(&paths.opencode_home.join("opencode.json"))?;
        assert_eq!(opencode["theme"], json!("dark"));
        assert_eq!(opencode["mcp"]["other"]["type"], json!("local"));
        assert!(opencode["mcp"].get("siftrun").is_none());
        let windsurf = read_json(&paths.windsurf_home.join("mcp_config.json"))?;
        assert_eq!(
            windsurf["mcpServers"]["other"]["command"],
            json!("other-windsurf")
        );
        assert!(windsurf["mcpServers"].get("siftrun").is_none());

        assert_eq!(
            read_text(&paths.pi_agent_home.join("AGENTS.md"))?,
            "pi user rules\n"
        );
        assert_eq!(
            read_text(&paths.claude_config_dir.join("CLAUDE.md"))?,
            "claude user rules\n"
        );
        assert_eq!(
            read_text(&paths.cursor_home.join("rules").join("siftrun.mdc"))?,
            "cursor user rules\n"
        );
        assert_eq!(
            read_text(&paths.codex_home.join("AGENTS.md"))?,
            "codex user rules\n"
        );
        assert_eq!(
            read_text(&paths.antigravity_home.join("GEMINI.md"))?,
            "antigravity user rules\n"
        );
        let pi_backup = fs::read(paths.pi_agent_home.join("mcp.json.siftrun.bak"))?;
        assert!(pi_backup.starts_with(&[0xEF, 0xBB, 0xBF]));

        let after_first = snapshot_tree(root.path())?;
        let repeat_opts = UninstallOptions {
            dry_run: false,
            only: None,
            install_dir: Some(root.path().join("install-bin")),
            remove_binary: true,
        };
        run_uninstall(&paths, &repeat_opts)?;
        assert_eq!(snapshot_tree(root.path())?, after_first);
        Ok(())
    }

    #[test]
    fn only_filter_restricts_clients_and_malformed_configs_fail_cleanly()
    -> Result<(), Box<dyn Error>> {
        let root = TempRoot::new("only_and_malformed")?;
        let paths = HomePaths::from_root(root.path());
        seed_all_clients(&paths)?;
        let source = create_fake_binary(root.path())?;
        let cursor_before = fs::read(paths.cursor_home.join("mcp.json"))?;
        let claude_before = fs::read(paths.claude_json_dir.join(".claude.json"))?;
        let options = InstallOptions {
            dry_run: false,
            with_rules: true,
            only: Some(vec![ClientKind::Pi]),
            install_dir: Some(root.path().join("install-bin")),
            no_copy: false,
            workspace: None,
            auditor_kind: Some("noop".to_owned()),
            auditor_dir: None,
        };
        run_install(&source, &paths, &options)?;
        let pi = read_json(&paths.pi_agent_home.join("mcp.json"))?;
        assert_eq!(
            pi["mcpServers"]["siftrun"]["args"],
            json!(["--auditor-kind", "noop"])
        );
        assert_eq!(fs::read(paths.cursor_home.join("mcp.json"))?, cursor_before);
        assert_eq!(
            fs::read(paths.claude_json_dir.join(".claude.json"))?,
            claude_before
        );
        assert_eq!(
            read_text(&paths.cursor_home.join("rules").join("siftrun.mdc"))?,
            "cursor user rules\n"
        );

        let malformed_root = TempRoot::new("malformed")?;
        let malformed_paths = HomePaths::from_root(malformed_root.path());
        write_file(
            &malformed_paths.pi_agent_home.join("mcp.json"),
            b"{ not json",
        )?;
        write_file(
            &malformed_paths.codex_home.join("config.toml"),
            b"[broken toml\n",
        )?;
        let malformed_source = create_fake_binary(malformed_root.path())?;
        let before = snapshot_tree(malformed_root.path())?;
        let pi_bad_opts = InstallOptions {
            dry_run: false,
            with_rules: true,
            only: Some(vec![ClientKind::Pi]),
            install_dir: Some(malformed_root.path().join("install-bin")),
            no_copy: false,
            workspace: None,
            auditor_kind: None,
            auditor_dir: None,
        };
        assert!(run_install(&malformed_source, &malformed_paths, &pi_bad_opts).is_err());
        assert_eq!(snapshot_tree(malformed_root.path())?, before);
        let codex_bad_opts = InstallOptions {
            dry_run: false,
            with_rules: true,
            only: Some(vec![ClientKind::Codex]),
            install_dir: Some(malformed_root.path().join("install-bin")),
            no_copy: false,
            workspace: None,
            auditor_kind: None,
            auditor_dir: None,
        };
        assert!(run_install(&malformed_source, &malformed_paths, &codex_bad_opts).is_err());
        assert_eq!(snapshot_tree(malformed_root.path())?, before);
        let uninstall_bad_opts = UninstallOptions {
            dry_run: false,
            only: Some(vec![ClientKind::Pi, ClientKind::Codex]),
            install_dir: Some(malformed_root.path().join("install-bin")),
            remove_binary: false,
        };
        assert!(run_uninstall(&malformed_paths, &uninstall_bad_opts).is_err());
        assert_eq!(snapshot_tree(malformed_root.path())?, before);
        Ok(())
    }

    #[test]
    fn only_parser_deduplicates_and_lists_valid_ids_on_errors() -> Result<(), Box<dyn Error>> {
        assert_eq!(
            parse_only_list("pi, cursor,pi")?,
            vec![ClientKind::Pi, ClientKind::Cursor]
        );
        let empty = match parse_only_list(" ") {
            Ok(_) => return Err("expected empty --only error".into()),
            Err(err) => err.to_string(),
        };
        for id in CLIENT_IDS {
            assert!(empty.contains(id));
        }
        let unknown = match parse_only_list("pi,unknown,codex") {
            Ok(_) => return Err("expected unknown --only error".into()),
            Err(err) => err.to_string(),
        };
        assert!(unknown.contains("unknown"));
        for id in CLIENT_IDS {
            assert!(unknown.contains(id));
        }
        assert!(normalize_auditor_kind("MANUSIFT")? == "manusift");
        assert!(normalize_auditor_kind("bogus").is_err());
        Ok(())
    }

    #[test]
    fn uninstall_reports_unmatched_marker_warning_without_deleting_content()
    -> Result<(), Box<dyn Error>> {
        let root = TempRoot::new("marker_warning")?;
        let paths = HomePaths::from_root(root.path());
        let rule_path = paths.cursor_home.join("rules").join("siftrun.mdc");
        let content = "keep user rules\n<!-- siftrun:start -->\nstill user content\n";
        write_file(&rule_path, content.as_bytes())?;
        let options = UninstallOptions {
            dry_run: false,
            only: Some(vec![ClientKind::Cursor]),
            install_dir: Some(root.path().join("install-bin")),
            remove_binary: false,
        };
        let lines = run_uninstall(&paths, &options)?;
        assert_eq!(read_text(&rule_path)?, content);
        assert!(lines.iter().any(|line| line.contains("warning")));
        assert!(lines.iter().any(|line| line.contains("unmatched")));
        Ok(())
    }

    #[test]
    fn rule_marker_upsert_and_strip_are_idempotent_and_preserve_user_text()
    -> Result<(), Box<dyn Error>> {
        let path = PathBuf::from("AGENTS.md");
        let first = upsert_rule_text(Some("user rules\n"), &path)?;
        let second = upsert_rule_text(Some(&first), &path)?;
        assert_eq!(first, second);
        let stripped = strip_rule_text(&second, &path);
        assert!(stripped.changed);
        assert!(stripped.warning.is_none());
        assert_eq!(stripped.content, "user rules\n");
        let from_empty = upsert_rule_text(None, &path)?;
        let stripped_empty = strip_rule_text(&from_empty, &path);
        assert_eq!(stripped_empty.content, "");
        let no_markers = strip_rule_text("plain user rules\n", &path);
        assert!(!no_markers.changed);
        assert_eq!(no_markers.content, "plain user rules\n");
        assert!(upsert_rule_text(Some("before\n<!-- siftrun:start -->\nno end\n"), &path).is_err());
        Ok(())
    }

    #[test]
    fn doctor_reports_statuses_and_never_writes_into_workspace() -> Result<(), Box<dyn Error>> {
        let root = TempRoot::new("doctor")?;
        let paths = HomePaths::from_root(root.path());
        let source = create_fake_binary(root.path())?;
        let install_opts = InstallOptions {
            dry_run: false,
            with_rules: false,
            only: Some(vec![ClientKind::Pi]),
            install_dir: Some(root.path().join("install-bin")),
            no_copy: true,
            workspace: None,
            auditor_kind: None,
            auditor_dir: None,
        };
        run_install(&source, &paths, &install_opts)?;
        let workspace = root.path().join("doctor-workspace");
        fs::create_dir_all(&workspace)?;
        let auditor_dir = root.path().join("manusift-repo");
        fs::create_dir_all(auditor_dir.join("manusift_runtime"))?;
        let doctor_opts = DoctorOptions {
            workspace: Some(workspace.clone()),
            auditor_dir: Some(auditor_dir),
            only: Some(vec![ClientKind::Pi, ClientKind::Cursor]),
        };
        let lines = run_doctor(&source, &paths, &doctor_opts)?;
        assert!(
            lines
                .iter()
                .any(|line| line.contains("client [pi]: configured"))
        );
        assert!(
            lines
                .iter()
                .any(|line| line.contains("client [cursor]: not_detected"))
        );
        assert!(lines.iter().any(|line| line.contains("workspace:")));
        assert!(lines.iter().any(|line| line.contains("sqlite_wal:")));
        assert!(lines.iter().any(|line| line.contains("manusift:")));
        assert!(lines.iter().any(|line| line.contains("python_env:")));
        assert_eq!(fs::read_dir(&workspace)?.count(), 0);

        let missing_opts = DoctorOptions {
            workspace: Some(root.path().join("does-not-exist")),
            auditor_dir: None,
            only: Some(vec![ClientKind::Pi]),
        };
        assert!(run_doctor(&source, &paths, &missing_opts).is_err());
        Ok(())
    }

    fn find_python_interpreter() -> Option<&'static str> {
        let candidates: &[&'static str] = if cfg!(windows) {
            &["python", "python3", "py"]
        } else {
            &["python3", "python"]
        };
        for candidate in candidates {
            let probe = Command::new(candidate)
                .arg("--version")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            if probe.is_ok() {
                return Some(candidate);
            }
        }
        None
    }

    #[test]
    fn python_probe_script_preserves_exact_python_indentation() {
        assert!(PYTHON_PROBE_SCRIPT.contains("\n    import torch\n"));
        assert!(PYTHON_PROBE_SCRIPT.contains("\n    pass\n"));
        assert!(PYTHON_PROBE_SCRIPT.contains("\ntry:\n"));
        assert!(PYTHON_PROBE_SCRIPT.contains("\nexcept Exception as e:\n"));
        assert!(!PYTHON_PROBE_SCRIPT.contains(":\nimport"));
        assert!(!PYTHON_PROBE_SCRIPT.contains(":\npass"));
    }

    #[test]
    fn parse_python_probe_handles_torch_no_torch_and_malformed_output() {
        let torch_cuda = parse_python_probe(
            "{\"python\":\"3.12.1\",\"torch\":\"2.14.1\",\"cuda\":true}\n",
            "python",
        );
        assert_eq!(
            torch_cuda.as_deref(),
            Some("python_env: interpreter=python python=3.12.1 torch=2.14.1 cuda=yes")
        );
        let torch_no_cuda = parse_python_probe(
            "{\"python\":\"3.12.1\",\"torch\":\"2.0.0\",\"cuda\":false}\n",
            "python3",
        );
        assert_eq!(
            torch_no_cuda.as_deref(),
            Some("python_env: interpreter=python3 python=3.12.1 torch=2.0.0 cuda=no")
        );
        let no_torch = parse_python_probe(
            "{\"python\":\"3.11.9\",\"torch\":null,\"cuda\":null,\"torch_error\":\"ModuleNotFoundError\"}\n",
            "python3",
        );
        assert_eq!(
            no_torch.as_deref(),
            Some("python_env: interpreter=python3 python=3.11.9 torch=missing cuda=unknown")
        );
        assert_eq!(parse_python_probe("not json", "python"), None);
        assert_eq!(parse_python_probe("", "python"), None);
        assert_eq!(parse_python_probe("  \n\n", "python"), None);
    }

    #[test]
    fn python_probe_script_compiles_with_real_python_when_available() -> Result<(), Box<dyn Error>>
    {
        let Some(interpreter) = find_python_interpreter() else {
            return Ok(());
        };
        let output = Command::new(interpreter)
            .arg("-c")
            .arg("import sys; compile(sys.argv[1], '<siftrun_probe>', 'exec'); print('ok')")
            .arg(PYTHON_PROBE_SCRIPT)
            .stdin(Stdio::null())
            .output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "python compile failed: {stderr}");
        assert!(!stderr.contains("IndentationError"));
        Ok(())
    }

    #[test]
    fn bounded_pipe_reading_caps_oversized_output_and_probe_timeout() -> Result<(), Box<dyn Error>>
    {
        let capped = read_bounded_pipe(std::io::repeat(7u8), 1024);
        assert_eq!(capped.len(), 1024);
        assert!(capped.iter().all(|byte| *byte == 7));
        let exact = read_bounded_pipe("abcdef".as_bytes(), 4);
        assert_eq!(exact, b"abcd");

        if let Some(interpreter) = find_python_interpreter() {
            let oversized =
                run_probe_script(interpreter, "print('x'*20000)\n", Duration::from_secs(5));
            match oversized {
                ProbeProcessOutcome::Output(bytes) => {
                    assert!(bytes.len() <= PYTHON_PROBE_MAX_STDOUT_BYTES as usize);
                    assert!(bytes.len() >= 8192);
                }
                other => {
                    return Err(format!("unexpected oversized probe outcome: {other:?}").into());
                }
            }
            let timed_out = run_probe_script(
                interpreter,
                "import time\ntime.sleep(2)\n",
                Duration::from_millis(100),
            );
            assert_eq!(timed_out, ProbeProcessOutcome::TimedOut);
        }
        Ok(())
    }

    #[test]
    fn atomic_writes_and_binary_copies_use_unique_temps_without_leftovers()
    -> Result<(), Box<dyn Error>> {
        let root = TempRoot::new("unique_temps")?;
        let target = root.path().join("config.json");
        for index in 0u32..64 {
            let payload = format!("payload-{index}");
            write_atomic(&target, payload.as_bytes())?;
            assert_eq!(read_text(&target)?, payload);
        }
        let config_entries: Vec<PathBuf> = fs::read_dir(root.path())?
            .filter_map(|entry| entry.ok().map(|item| item.path()))
            .collect();
        assert_eq!(config_entries.len(), 1);

        let source = create_fake_binary(root.path())?;
        let bin_dir = root.path().join("bin-out");
        let target_bin = bin_dir.join(binary_name());
        for _ in 0u32..64 {
            copy_binary_atomic(&source, &target_bin)?;
            assert_eq!(read_text(&target_bin)?, "fake-binary-payload");
        }
        let bin_entries: Vec<PathBuf> = fs::read_dir(&bin_dir)?
            .filter_map(|entry| entry.ok().map(|item| item.path()))
            .collect();
        assert_eq!(bin_entries.len(), 1);
        assert_eq!(bin_entries[0], target_bin);
        let leftovers: Vec<PathBuf> = bin_entries
            .iter()
            .filter(|path| path.to_string_lossy().contains(".siftrun-tmp-"))
            .cloned()
            .collect();
        assert!(leftovers.is_empty());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&target_bin)?.permissions().mode() & 0o777;
            assert_eq!(mode, 0o755);
        }

        let missing_dir = root.path().join("missing-out");
        let missing_target = missing_dir.join(binary_name());
        assert!(copy_binary_atomic(&root.path().join("missing-source"), &missing_target).is_err());
        assert_eq!(fs::read_dir(&missing_dir)?.count(), 0);
        Ok(())
    }

    #[test]
    fn locate_markers_rejects_reversed_lone_nested_and_trailing_markers()
    -> Result<(), Box<dyn Error>> {
        assert!(matches!(
            locate_markers(RULE_BLOCK),
            MarkerStatus::Complete { .. }
        ));
        let cases: Vec<(&str, String)> = vec![
            (
                "reversed",
                format!("user notes\n{RULE_END_MARKER}\nmid\n{RULE_START_MARKER}\nkeep\n"),
            ),
            ("lone_end", format!("user notes\n{RULE_END_MARKER}\nkeep\n")),
            (
                "nested_unclosed_start",
                format!("user notes\n{RULE_START_MARKER}\nimportant notes\n{RULE_BLOCK}\n"),
            ),
            (
                "trailing_start",
                format!("{RULE_BLOCK}\nuser tail\n{RULE_START_MARKER}\n"),
            ),
            (
                "trailing_end",
                format!("{RULE_BLOCK}\nuser tail\n{RULE_END_MARKER}\n"),
            ),
        ];
        let marker_path = PathBuf::from("AGENTS.md");
        for (label, text) in cases {
            assert!(
                matches!(locate_markers(&text), MarkerStatus::Incomplete),
                "case {label} should be Incomplete"
            );
            assert!(
                upsert_rule_text(Some(&text), &marker_path).is_err(),
                "case {label} upsert must refuse"
            );
            let strip = strip_rule_text(&text, &marker_path);
            assert!(!strip.changed, "case {label} strip must not change");
            assert_eq!(strip.content, text, "case {label} strip must preserve");
            assert!(strip.warning.is_some());

            let root = TempRoot::new(label)?;
            let paths = HomePaths::from_root(root.path());
            let rule_path = paths.cursor_home.join("rules").join("siftrun.mdc");
            write_file(&rule_path, text.as_bytes())?;
            let options = UninstallOptions {
                dry_run: false,
                only: Some(vec![ClientKind::Cursor]),
                install_dir: Some(root.path().join("install-bin")),
                remove_binary: false,
            };
            let lines = run_uninstall(&paths, &options)?;
            assert_eq!(
                read_text(&rule_path)?,
                text,
                "case {label} file must be untouched"
            );
            assert!(lines.iter().any(|line| line.contains("warning")));
        }
        Ok(())
    }
}
