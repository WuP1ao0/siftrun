use std::fmt;
use std::str::FromStr;

use crate::constants::{MAX_ID_LEN, MAX_NAME_LEN, MAX_PAPER_CLAIMS_PER_DOC, MAX_REASON_LEN};
use crate::envelope::{EnvelopeShrinkable, ShrinkOutcome, truncate_utf8_bytes};
use crate::error::CoreError;
use crate::guard::GuardGoal;
use crate::ids::{ArtifactRef, ExperimentId, WorkspaceId, validate_relative_path};

const MIN_SHRINK_CONTENT_BYTES: usize = 256;
const MIN_SHRINK_TEXT_BYTES: usize = 120;

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum EnvManagerKind {
    #[default]
    Auto,
    Uv,
    Venv,
    Conda,
}

impl EnvManagerKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Uv => "uv",
            Self::Venv => "venv",
            Self::Conda => "conda",
        }
    }
}

impl fmt::Display for EnvManagerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EnvManagerKind {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "uv" => Ok(Self::Uv),
            "venv" => Ok(Self::Venv),
            "conda" => Ok(Self::Conda),
            other => Err(CoreError::InvalidInput(format!(
                "unknown env manager kind: {other}"
            ))),
        }
    }
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum EnvMode {
    #[default]
    Inherit,
    WorkspaceVenv,
}

impl EnvMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inherit => "inherit",
            Self::WorkspaceVenv => "workspace_venv",
        }
    }
}

impl fmt::Display for EnvMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EnvMode {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "inherit" => Ok(Self::Inherit),
            "workspace_venv" => Ok(Self::WorkspaceVenv),
            other => Err(CoreError::InvalidInput(format!(
                "unknown env mode: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvBootstrapAction {
    Reuse,
    UvSync,
    VenvPip,
    CondaCreate,
    MissingModules,
    Unavailable,
}

impl EnvBootstrapAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reuse => "reuse",
            Self::UvSync => "uv_sync",
            Self::VenvPip => "venv_pip",
            Self::CondaCreate => "conda_create",
            Self::MissingModules => "missing_modules",
            Self::Unavailable => "unavailable",
        }
    }
}

impl fmt::Display for EnvBootstrapAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EnvBootstrapAction {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "reuse" => Ok(Self::Reuse),
            "uv_sync" => Ok(Self::UvSync),
            "venv_pip" => Ok(Self::VenvPip),
            "conda_create" => Ok(Self::CondaCreate),
            "missing_modules" => Ok(Self::MissingModules),
            "unavailable" => Ok(Self::Unavailable),
            other => Err(CoreError::InvalidInput(format!(
                "unknown env bootstrap action: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct InstallPlan {
    pub action: EnvBootstrapAction,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<Vec<String>>,
    #[serde(default)]
    pub requires_network: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interpreter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EnvBootstrapResult {
    pub action: EnvBootstrapAction,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interpreter: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub installed_packages: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<InstallPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_exp_id: Option<ExperimentId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssetMappingMode {
    Symlink,
    Hardlink,
    Copy,
    AlreadyMapped,
}

impl AssetMappingMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Symlink => "symlink",
            Self::Hardlink => "hardlink",
            Self::Copy => "copy",
            Self::AlreadyMapped => "already_mapped",
        }
    }
}

impl fmt::Display for AssetMappingMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AssetMappingMode {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "symlink" => Ok(Self::Symlink),
            "hardlink" => Ok(Self::Hardlink),
            "copy" => Ok(Self::Copy),
            "already_mapped" => Ok(Self::AlreadyMapped),
            other => Err(CoreError::InvalidInput(format!(
                "unknown asset mapping mode: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AssetCacheRecord {
    pub asset_id: String,
    pub source_url: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub cache_path: String,
    pub created_at_ms: i64,
    pub last_used_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AssetMapping {
    pub asset_id: String,
    pub workspace_rel: String,
    pub cache_path: String,
    pub mode: AssetMappingMode,
    pub sha256: String,
    pub size_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copied_warning: Option<String>,
}

fn decode_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_once_ascii(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'%'
            && idx + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (
                decode_hex_nibble(bytes[idx + 1]),
                decode_hex_nibble(bytes[idx + 2]),
            )
        {
            let decoded = (hi << 4) | lo;
            if decoded.is_ascii() {
                out.push(char::from(decoded));
                idx += 3;
                continue;
            }
        }
        if let Some(ch) = input[idx..].chars().next() {
            out.push(ch);
            idx += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn contains_encoded_traversal_token(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    lower.contains("%2e%2e")
        || lower.contains("%2e.")
        || lower.contains(".%2e")
        || lower.contains("%5c")
        || lower.contains("%00")
}

fn check_decoded_path_traversal(path_part: &str) -> Result<(), CoreError> {
    let mut current = path_part.to_owned();
    for _ in 0..4 {
        if current.contains('\\') || current.contains('\0') {
            return Err(CoreError::PathTraversalDenied(
                "asset URL path must not contain backslash or NUL".to_owned(),
            ));
        }
        if current.is_empty() || current.starts_with('/') {
            return Err(CoreError::InvalidInput(
                "asset URL must contain a non-empty path".to_owned(),
            ));
        }
        for segment in current.split('/') {
            if segment == ".." {
                return Err(CoreError::PathTraversalDenied(
                    "asset URL path must not contain '..' segment".to_owned(),
                ));
            }
        }
        let next = percent_decode_once_ascii(&current);
        if next == current {
            break;
        }
        current = next;
    }
    Ok(())
}

fn validate_hf_component(label: &str, part: &str) -> Result<(), CoreError> {
    if part.is_empty() {
        return Err(CoreError::InvalidInput(format!(
            "hf:// URL {label} must not be empty"
        )));
    }
    if contains_encoded_traversal_token(part) {
        return Err(CoreError::PathTraversalDenied(format!(
            "hf:// URL {label} contains forbidden traversal sequence"
        )));
    }
    let mut current = part.to_owned();
    for _ in 0..4 {
        if current == "."
            || current == ".."
            || current.contains('/')
            || current.contains('\\')
            || current.contains('\0')
        {
            return Err(CoreError::PathTraversalDenied(format!(
                "hf:// URL {label} contains forbidden traversal sequence"
            )));
        }
        if current.contains('?')
            || current.contains('#')
            || current.contains('@')
            || current.contains(':')
        {
            return Err(CoreError::InvalidInput(format!(
                "hf:// URL {label} contains forbidden characters"
            )));
        }
        let next = percent_decode_once_ascii(&current);
        if next == current {
            break;
        }
        current = next;
    }
    Ok(())
}

fn validate_url_path(path_and_more: &str) -> Result<(), CoreError> {
    if path_and_more.contains('\\') {
        return Err(CoreError::PathTraversalDenied(
            "asset URL path must not contain backslash".to_owned(),
        ));
    }
    if contains_encoded_traversal_token(path_and_more) {
        return Err(CoreError::PathTraversalDenied(
            "asset URL path must not contain percent-encoded traversal or separator".to_owned(),
        ));
    }
    let path_part = path_and_more
        .split(['?', '#'])
        .next()
        .unwrap_or(path_and_more);
    check_decoded_path_traversal(path_part)?;
    Ok(())
}

fn validate_url_authority(authority: &str) -> Result<(), CoreError> {
    if authority.is_empty() {
        return Err(CoreError::InvalidInput(
            "asset URL authority must not be empty".to_owned(),
        ));
    }
    if authority.contains('@') {
        return Err(CoreError::InvalidInput(
            "asset URL must not contain userinfo '@'".to_owned(),
        ));
    }
    if authority.contains('?') || authority.contains('#') || authority.contains('\\') {
        return Err(CoreError::InvalidInput(
            "asset URL authority contains forbidden characters".to_owned(),
        ));
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let Some(close_idx) = rest.find(']') else {
            return Err(CoreError::InvalidInput(
                "asset URL IPv6 authority is missing closing ']'".to_owned(),
            ));
        };
        let host = &rest[..close_idx];
        if host.is_empty() {
            return Err(CoreError::InvalidInput(
                "asset URL IPv6 host must not be empty".to_owned(),
            ));
        }
        let after = &rest[close_idx + 1..];
        if !after.is_empty() {
            let Some(port_str) = after.strip_prefix(':') else {
                return Err(CoreError::InvalidInput(
                    "asset URL authority has invalid suffix after IPv6 host".to_owned(),
                ));
            };
            let port = port_str.parse::<u16>().map_err(|_| {
                CoreError::InvalidInput("asset URL has invalid port number".to_owned())
            })?;
            if port == 0 {
                return Err(CoreError::InvalidInput(
                    "asset URL port must be non-zero".to_owned(),
                ));
            }
        }
        return Ok(());
    }

    let (host, port_opt) = match authority.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (authority, None),
    };
    if host.is_empty() || host.starts_with('-') || host.starts_with('.') || host.ends_with('.') {
        return Err(CoreError::InvalidInput(
            "asset URL host is invalid".to_owned(),
        ));
    }
    if let Some(port_str) = port_opt {
        let port = port_str
            .parse::<u16>()
            .map_err(|_| CoreError::InvalidInput("asset URL has invalid port number".to_owned()))?;
        if port == 0 {
            return Err(CoreError::InvalidInput(
                "asset URL port must be non-zero".to_owned(),
            ));
        }
    }
    Ok(())
}

pub fn validate_asset_url(raw: &str) -> Result<String, CoreError> {
    if raw.is_empty() {
        return Err(CoreError::InvalidInput(
            "asset URL must not be empty".to_owned(),
        ));
    }
    if raw.starts_with('-') {
        return Err(CoreError::InvalidInput(
            "asset URL must not start with '-'".to_owned(),
        ));
    }
    if raw.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return Err(CoreError::InvalidInput(
            "asset URL must not contain control or whitespace characters".to_owned(),
        ));
    }

    if raw.len() >= 5 && raw.as_bytes()[..5].eq_ignore_ascii_case(b"hf://") {
        let rest = &raw[5..];
        let Some((org, after_org)) = rest.split_once('/') else {
            return Err(CoreError::InvalidInput(
                "hf:// URL must have format hf://<org>/<repo>/<path>".to_owned(),
            ));
        };
        let Some((repo, path)) = after_org.split_once('/') else {
            return Err(CoreError::InvalidInput(
                "hf:// URL must have format hf://<org>/<repo>/<path>".to_owned(),
            ));
        };
        for (label, part) in [("org", org), ("repo", repo)] {
            validate_hf_component(label, part)?;
        }
        validate_url_path(path)?;
        return Ok(format!(
            "https://huggingface.co/{org}/{repo}/resolve/main/{path}"
        ));
    }

    let (scheme, rest) = if raw.len() >= 8 && raw.as_bytes()[..8].eq_ignore_ascii_case(b"https://")
    {
        ("https://", &raw[8..])
    } else if raw.len() >= 7 && raw.as_bytes()[..7].eq_ignore_ascii_case(b"http://") {
        ("http://", &raw[7..])
    } else {
        return Err(CoreError::InvalidInput(
            "asset URL must use https://, http://, or hf:// scheme".to_owned(),
        ));
    };

    let Some(slash_idx) = rest.find('/') else {
        return Err(CoreError::InvalidInput(
            "asset URL must include a non-empty path".to_owned(),
        ));
    };
    let authority = &rest[..slash_idx];
    let path_and_more = &rest[slash_idx + 1..];
    validate_url_authority(authority)?;
    validate_url_path(path_and_more)?;
    Ok(format!("{scheme}{authority}/{path_and_more}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PaperSourceKind {
    LocalTex,
    LocalTarGz,
    Arxiv,
}

impl PaperSourceKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalTex => "local_tex",
            Self::LocalTarGz => "local_tar_gz",
            Self::Arxiv => "arxiv",
        }
    }
}

impl fmt::Display for PaperSourceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PaperSourceKind {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "local_tex" => Ok(Self::LocalTex),
            "local_tar_gz" => Ok(Self::LocalTarGz),
            "arxiv" => Ok(Self::Arxiv),
            other => Err(CoreError::InvalidInput(format!(
                "unknown paper source kind: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PaperDocRecord {
    pub doc_id: String,
    pub workspace_id: WorkspaceId,
    pub source_kind: PaperSourceKind,
    pub source_ref: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub source_sha256: String,
    pub chunk_count: u32,
    pub claim_count: u32,
    pub imported_at_ms: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PaperChunkKind {
    Section,
    Equation,
    Table,
}

impl PaperChunkKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Section => "section",
            Self::Equation => "equation",
            Self::Table => "table",
        }
    }
}

impl fmt::Display for PaperChunkKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PaperChunkKind {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "section" => Ok(Self::Section),
            "equation" => Ok(Self::Equation),
            "table" => Ok(Self::Table),
            other => Err(CoreError::InvalidInput(format!(
                "unknown paper chunk kind: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PaperChunkRecord {
    pub chunk_id: String,
    pub doc_id: String,
    pub kind: PaperChunkKind,
    pub ordinal: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub title: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_start: Option<u32>,
}

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PaperClaimStatus {
    #[default]
    Unverified,
    Verified,
    Failed,
}

impl PaperClaimStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unverified => "unverified",
            Self::Verified => "verified",
            Self::Failed => "failed",
        }
    }
}

impl fmt::Display for PaperClaimStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PaperClaimStatus {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "unverified" => Ok(Self::Unverified),
            "verified" => Ok(Self::Verified),
            "failed" => Ok(Self::Failed),
            other => Err(CoreError::InvalidInput(format!(
                "unknown paper claim status: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PaperClaimRecord {
    pub claim_id: String,
    pub doc_id: String,
    pub table_id: String,
    pub method_label: String,
    pub metric_name: String,
    pub goal: GuardGoal,
    pub expected_value: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<String>,
    #[serde(default)]
    pub status: PaperClaimStatus,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ClaimVerdict {
    pub claim_id: String,
    pub table_id: String,
    pub method_label: String,
    pub metric_name: String,
    pub goal: GuardGoal,
    pub expected_value: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    pub passed: bool,
    pub status: PaperClaimStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PaperSpecMode {
    Import,
    Sections,
    Section,
    Tables,
    Claims,
    Search,
}

impl PaperSpecMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Import => "import",
            Self::Sections => "sections",
            Self::Section => "section",
            Self::Tables => "tables",
            Self::Claims => "claims",
            Self::Search => "search",
        }
    }
}

impl fmt::Display for PaperSpecMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PaperSpecMode {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "import" => Ok(Self::Import),
            "sections" => Ok(Self::Sections),
            "section" => Ok(Self::Section),
            "tables" => Ok(Self::Tables),
            "claims" => Ok(Self::Claims),
            "search" => Ok(Self::Search),
            other => Err(CoreError::InvalidInput(format!(
                "unknown paper spec mode: {other}"
            ))),
        }
    }
}

pub fn validate_arxiv_id(raw: &str) -> Result<String, CoreError> {
    if raw.is_empty() {
        return Err(CoreError::InvalidInput(
            "arxiv_id must not be empty".to_owned(),
        ));
    }
    if raw.contains("..") || raw.contains('/') || raw.contains('\\') {
        return Err(CoreError::PathTraversalDenied(
            "arxiv_id must not contain path traversal characters".to_owned(),
        ));
    }
    if raw.len() > MAX_ID_LEN {
        return Err(CoreError::InvalidInput(format!(
            "arxiv_id length {} exceeds limit {MAX_ID_LEN}",
            raw.len()
        )));
    }
    if raw
        .chars()
        .any(|ch| ch.is_control() || ch.is_whitespace() || !ch.is_ascii())
    {
        return Err(CoreError::InvalidInput(
            "arxiv_id must contain only ASCII digits, '.', and optional version suffix".to_owned(),
        ));
    }
    let bytes = raw.as_bytes();
    if bytes.len() < 9 || !bytes[0..4].iter().all(u8::is_ascii_digit) || bytes[4] != b'.' {
        return Err(CoreError::InvalidInput(format!(
            "invalid arxiv_id format: {raw}"
        )));
    }
    let after_dot = &bytes[5..];
    let id_digits = after_dot
        .iter()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    if id_digits != 4 && id_digits != 5 {
        return Err(CoreError::InvalidInput(format!(
            "invalid arxiv_id format: {raw}"
        )));
    }
    let suffix = &after_dot[id_digits..];
    if suffix.is_empty() {
        return Ok(raw.to_owned());
    }
    if suffix.len() < 2
        || suffix[0] != b'v'
        || !matches!(suffix[1], b'1'..=b'9')
        || !suffix[2..].iter().all(u8::is_ascii_digit)
    {
        return Err(CoreError::InvalidInput(format!(
            "invalid arxiv_id version suffix: {raw}"
        )));
    }
    Ok(raw.to_owned())
}

fn validate_paper_doc_id(doc_id: &str) -> Result<(), CoreError> {
    if doc_id.is_empty() {
        return Err(CoreError::InvalidInput(
            "doc_id must not be empty".to_owned(),
        ));
    }
    if doc_id.len() > MAX_ID_LEN {
        return Err(CoreError::InvalidInput(format!(
            "doc_id length {} exceeds limit {MAX_ID_LEN}",
            doc_id.len()
        )));
    }
    if doc_id.contains("..") || doc_id.contains('/') || doc_id.contains('\\') {
        return Err(CoreError::PathTraversalDenied(
            "doc_id contains forbidden path sequence".to_owned(),
        ));
    }
    if doc_id.starts_with('.')
        || !doc_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
    {
        return Err(CoreError::InvalidInput(
            "doc_id must contain only ASCII alphanumeric, '-', '_', or '.'".to_owned(),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PaperSpecInput {
    pub mode: PaperSpecMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arxiv_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_id: Option<ExperimentId>,
}

impl PaperSpecInput {
    pub fn validate(&self) -> Result<(), CoreError> {
        if let Some(doc_id) = &self.doc_id {
            validate_paper_doc_id(doc_id)?;
        }
        if let Some(limit) = self.limit {
            if limit == 0 {
                return Err(CoreError::InvalidInput(
                    "paper spec limit must be greater than zero".to_owned(),
                ));
            }
            let limit_usize = usize::try_from(limit).unwrap_or(usize::MAX);
            if limit_usize > MAX_PAPER_CLAIMS_PER_DOC {
                return Err(CoreError::InvalidInput(format!(
                    "paper spec limit {limit} exceeds limit {MAX_PAPER_CLAIMS_PER_DOC}"
                )));
            }
        }
        if self.mode != PaperSpecMode::Claims && self.exp_id.is_some() {
            return Err(CoreError::InvalidInput(
                "exp_id is only valid when paper spec mode is claims".to_owned(),
            ));
        }

        match self.mode {
            PaperSpecMode::Import => {
                if self.section_id.is_some() || self.query.is_some() {
                    return Err(CoreError::InvalidInput(
                        "import mode does not accept section_id or query".to_owned(),
                    ));
                }
                match (&self.source_path, &self.arxiv_id) {
                    (Some(source_path), None) => {
                        if source_path.trim().is_empty()
                            || source_path.chars().any(char::is_control)
                        {
                            return Err(CoreError::InvalidInput(
                                "source_path must be non-empty without control characters"
                                    .to_owned(),
                            ));
                        }
                        let normalized = validate_relative_path(source_path)?;
                        if normalized == "." {
                            return Err(CoreError::InvalidInput(
                                "source_path must refer to a file inside workspace".to_owned(),
                            ));
                        }
                    }
                    (None, Some(arxiv_id)) => {
                        let _ = validate_arxiv_id(arxiv_id)?;
                    }
                    (Some(_), Some(_)) => {
                        return Err(CoreError::InvalidInput(
                            "import mode accepts either source_path or arxiv_id, not both"
                                .to_owned(),
                        ));
                    }
                    (None, None) => {
                        return Err(CoreError::InvalidInput(
                            "import mode requires either source_path or arxiv_id".to_owned(),
                        ));
                    }
                }
            }
            PaperSpecMode::Section => {
                if self.source_path.is_some() || self.arxiv_id.is_some() || self.query.is_some() {
                    return Err(CoreError::InvalidInput(
                        "section mode does not accept source_path, arxiv_id, or query".to_owned(),
                    ));
                }
                let section_id = self.section_id.as_deref().ok_or_else(|| {
                    CoreError::InvalidInput("section mode requires section_id".to_owned())
                })?;
                if section_id.trim().is_empty()
                    || section_id.chars().count() > MAX_NAME_LEN
                    || section_id.chars().any(char::is_control)
                {
                    return Err(CoreError::InvalidInput(
                        "section_id must be non-empty, within limit, without control characters"
                            .to_owned(),
                    ));
                }
            }
            PaperSpecMode::Search => {
                if self.source_path.is_some()
                    || self.arxiv_id.is_some()
                    || self.section_id.is_some()
                {
                    return Err(CoreError::InvalidInput(
                        "search mode does not accept source_path, arxiv_id, or section_id"
                            .to_owned(),
                    ));
                }
                let query = self.query.as_deref().ok_or_else(|| {
                    CoreError::InvalidInput("search mode requires query".to_owned())
                })?;
                if query.trim().is_empty()
                    || query.chars().count() > MAX_REASON_LEN
                    || query.chars().any(char::is_control)
                {
                    return Err(CoreError::InvalidInput(
                        "search query must be non-empty, within limit, without control characters"
                            .to_owned(),
                    ));
                }
            }
            PaperSpecMode::Sections | PaperSpecMode::Tables | PaperSpecMode::Claims => {
                if self.source_path.is_some()
                    || self.arxiv_id.is_some()
                    || self.section_id.is_some()
                    || self.query.is_some()
                {
                    return Err(CoreError::InvalidInput(format!(
                        "{} mode does not accept source_path, arxiv_id, section_id, or query",
                        self.mode
                    )));
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PaperSectionView {
    pub chunk_id: String,
    pub ordinal: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excerpt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_start: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PaperTableView {
    pub chunk_id: String,
    pub ordinal: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub caption: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_start: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PaperSearchHit {
    pub chunk_id: String,
    pub kind: PaperChunkKind,
    pub ordinal: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub title: String,
    pub excerpt: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PaperSpecData {
    pub mode: PaperSpecMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<PaperDocRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub docs: Vec<PaperDocRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sections: Vec<PaperSectionView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section: Option<PaperSectionView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tables: Vec<PaperTableView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub claims: Vec<PaperClaimRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verdicts: Vec<ClaimVerdict>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hits: Vec<PaperSearchHit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_ref: Option<ArtifactRef>,
}

fn shrink_string_halving(text: &mut String, min_bytes: usize) -> bool {
    if text.len() <= min_bytes {
        return false;
    }
    let target = (text.len() / 2).max(min_bytes);
    let truncated = truncate_utf8_bytes(text, target);
    if truncated.len() < text.len() {
        *text = truncated;
        true
    } else {
        false
    }
}

impl EnvelopeShrinkable for PaperSpecData {
    fn shrink_step(&mut self) -> Option<ShrinkOutcome> {
        let artifact_ref = self.artifact_ref.clone();

        if self.hits.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        if self.tables.len() > 1 {
            self.tables.pop();
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        if let Some(table) = self.tables.first_mut()
            && shrink_string_halving(&mut table.content, MIN_SHRINK_CONTENT_BYTES)
        {
            return Some(ShrinkOutcome {
                omitted_delta: 0,
                next_cursor: None,
                artifact_ref,
            });
        }
        if self.tables.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        if self.verdicts.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        if self.claims.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        if self.sections.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        if let Some(section) = self.section.as_mut() {
            if let Some(content) = section.content.as_mut()
                && shrink_string_halving(content, MIN_SHRINK_CONTENT_BYTES)
            {
                return Some(ShrinkOutcome {
                    omitted_delta: 0,
                    next_cursor: None,
                    artifact_ref,
                });
            }
            if let Some(excerpt) = section.excerpt.as_mut()
                && shrink_string_halving(excerpt, MIN_SHRINK_TEXT_BYTES)
            {
                return Some(ShrinkOutcome {
                    omitted_delta: 0,
                    next_cursor: None,
                    artifact_ref,
                });
            }
            if section.content.take().is_some() {
                return Some(ShrinkOutcome {
                    omitted_delta: 1,
                    next_cursor: None,
                    artifact_ref,
                });
            }
            if section.excerpt.take().is_some() {
                return Some(ShrinkOutcome {
                    omitted_delta: 1,
                    next_cursor: None,
                    artifact_ref,
                });
            }
            self.section = None;
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        if self.docs.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        if let Some(note) = self.note.as_mut() {
            if shrink_string_halving(note, MIN_SHRINK_TEXT_BYTES) {
                return Some(ShrinkOutcome {
                    omitted_delta: 0,
                    next_cursor: None,
                    artifact_ref,
                });
            }
            self.note = None;
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        if let Some(doc) = self.doc.as_mut() {
            if let Some(title) = doc.title.as_mut()
                && shrink_string_halving(title, MIN_SHRINK_TEXT_BYTES)
            {
                return Some(ShrinkOutcome {
                    omitted_delta: 0,
                    next_cursor: None,
                    artifact_ref,
                });
            }
            if doc.title.take().is_some() {
                return Some(ShrinkOutcome {
                    omitted_delta: 0,
                    next_cursor: None,
                    artifact_ref,
                });
            }
            self.doc = None;
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        None
    }

    fn artifact_ref(&self) -> Option<ArtifactRef> {
        self.artifact_ref.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AssetCacheRecord, AssetMapping, AssetMappingMode, ClaimVerdict, EnvBootstrapAction,
        EnvBootstrapResult, EnvManagerKind, EnvMode, InstallPlan, PaperChunkKind, PaperChunkRecord,
        PaperClaimRecord, PaperClaimStatus, PaperDocRecord, PaperSearchHit, PaperSectionView,
        PaperSourceKind, PaperSpecData, PaperSpecInput, PaperSpecMode, PaperTableView,
        validate_arxiv_id, validate_asset_url,
    };
    use crate::constants::{MAX_ENVELOPE_BYTES, MAX_PAPER_CLAIMS_PER_DOC};
    use crate::envelope::{EnvelopeShrinkable, EnvelopeStatus, ResponseEnvelope};
    use crate::error::ErrorCode;
    use crate::guard::GuardGoal;
    use crate::hash::sha256_hex;
    use crate::ids::{ArtifactRef, ExperimentId, RequestId, WorkspaceId};

    #[test]
    fn env_and_asset_enums_and_structs_round_trip() -> Result<(), Box<dyn std::error::Error>> {
        for (raw, kind) in [
            ("auto", EnvManagerKind::Auto),
            ("uv", EnvManagerKind::Uv),
            ("venv", EnvManagerKind::Venv),
            ("conda", EnvManagerKind::Conda),
        ] {
            assert_eq!(kind.as_str(), raw);
            assert_eq!(kind.to_string(), raw);
            assert_eq!(raw.parse::<EnvManagerKind>()?, kind);
            assert_eq!(serde_json::to_string(&kind)?, format!("\"{raw}\""));
        }
        assert!("pipenv".parse::<EnvManagerKind>().is_err());

        for (raw, mode) in [
            ("inherit", EnvMode::Inherit),
            ("workspace_venv", EnvMode::WorkspaceVenv),
        ] {
            assert_eq!(mode.as_str(), raw);
            assert_eq!(raw.parse::<EnvMode>()?, mode);
        }

        for (raw, action) in [
            ("reuse", EnvBootstrapAction::Reuse),
            ("uv_sync", EnvBootstrapAction::UvSync),
            ("venv_pip", EnvBootstrapAction::VenvPip),
            ("conda_create", EnvBootstrapAction::CondaCreate),
            ("missing_modules", EnvBootstrapAction::MissingModules),
            ("unavailable", EnvBootstrapAction::Unavailable),
        ] {
            assert_eq!(action.as_str(), raw);
            assert_eq!(raw.parse::<EnvBootstrapAction>()?, action);
        }

        for (raw, mode) in [
            ("symlink", AssetMappingMode::Symlink),
            ("hardlink", AssetMappingMode::Hardlink),
            ("copy", AssetMappingMode::Copy),
            ("already_mapped", AssetMappingMode::AlreadyMapped),
        ] {
            assert_eq!(mode.as_str(), raw);
            assert_eq!(raw.parse::<AssetMappingMode>()?, mode);
        }

        let result = EnvBootstrapResult {
            action: EnvBootstrapAction::UvSync,
            dry_run: true,
            interpreter: Some(".venv/bin/python".to_owned()),
            installed_packages: vec!["torch==2.4.0".to_owned()],
            plan: Some(InstallPlan {
                action: EnvBootstrapAction::UvSync,
                steps: vec![vec!["uv".to_owned(), "sync".to_owned()]],
                requires_network: true,
                interpreter: Some(".venv/bin/python".to_owned()),
                note: None,
            }),
            log_exp_id: Some(ExperimentId::new("exp_boot_01")?),
            note: None,
        };
        let result_json = serde_json::to_string(&result)?;
        assert!(!result_json.contains("\"note\""));
        assert_eq!(
            serde_json::from_str::<EnvBootstrapResult>(&result_json)?,
            result
        );

        let record = AssetCacheRecord {
            asset_id: "asset_01".to_owned(),
            source_url: "https://example.com/weights.safetensors".to_owned(),
            sha256: sha256_hex(b"weights"),
            size_bytes: 1024,
            cache_path: ".siftrun/cache/asset_01".to_owned(),
            created_at_ms: 1_700_000_000_000,
            last_used_at_ms: 1_700_000_000_100,
        };
        let record_json = serde_json::to_string(&record)?;
        assert_eq!(
            serde_json::from_str::<AssetCacheRecord>(&record_json)?,
            record
        );

        let mapping = AssetMapping {
            asset_id: "asset_01".to_owned(),
            workspace_rel: "data/weights.safetensors".to_owned(),
            cache_path: record.cache_path,
            mode: AssetMappingMode::Symlink,
            sha256: record.sha256,
            size_bytes: 1024,
            copied_warning: None,
        };
        let mapping_json = serde_json::to_string(&mapping)?;
        assert!(!mapping_json.contains("\"copied_warning\""));
        assert_eq!(
            serde_json::from_str::<AssetMapping>(&mapping_json)?,
            mapping
        );
        Ok(())
    }

    #[test]
    fn validate_asset_url_accepts_valid_and_expands_hf_and_rejects_adversarial()
    -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            validate_asset_url("https://example.com/models/v1/model.bin")?,
            "https://example.com/models/v1/model.bin"
        );
        assert_eq!(
            validate_asset_url("https://example.com/models/my%20model/v1.0.bin?download=true")?,
            "https://example.com/models/my%20model/v1.0.bin?download=true"
        );
        assert_eq!(
            validate_asset_url("http://127.0.0.1:8080/data/train.parquet")?,
            "http://127.0.0.1:8080/data/train.parquet"
        );
        assert_eq!(
            validate_asset_url("https://[::1]:8443/datasets/sample.tar.gz")?,
            "https://[::1]:8443/datasets/sample.tar.gz"
        );
        assert_eq!(
            validate_asset_url("hf://openai-community/gpt2/model.safetensors")?,
            "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors"
        );
        assert_eq!(
            validate_asset_url("hf://meta-llama/Llama-3/sub/dir/tokenizer.json")?,
            "https://huggingface.co/meta-llama/Llama-3/resolve/main/sub/dir/tokenizer.json"
        );

        let rejected = [
            "",
            "   ",
            "-https://example.com/a.bin",
            "https://example.com/a b.bin",
            "https://example.com/a\u{00a0}b.bin",
            "https://example.com/a\n.bin",
            "file:///etc/passwd",
            "ftp://example.com/file.bin",
            "ssh://git@github.com/org/repo.git",
            "data:text/plain;base64,SGVsbG8=",
            "https://",
            "https://example.com",
            "https://example.com/",
            "https://example.com/?x=1",
            "https://user:pass@example.com/a.bin",
            "https://:8080/a.bin",
            "https://example.com:0/a.bin",
            "https://example.com/../etc/passwd",
            "https://example.com/a/../../secret",
            "https://example.com/%2e%2e/secret",
            "https://example.com/%2E%2E/secret",
            "https://example.com/a/..%2fsecret",
            "https://example.com/a/..%2Fsecret",
            "https://example.com/a%2f../secret",
            "https://example.com/a%2F../secret",
            "https://example.com/a/..%5csecret",
            "https://example.com/a/..%5Csecret",
            "https://example.com/a/..%252fsecret",
            "https://example.com/a/%252e%252e%252fsecret",
            "https://example.com/a%3f%2f..%2fsecret",
            "https://example.com/a\\b",
            "hf://",
            "hf://org",
            "hf://org/repo",
            "hf://org/repo/",
            "hf:///repo/file.bin",
            "hf://org//file.bin",
            "hf://org/repo/../secret",
            "hf://org/repo/%2e%2e/secret",
            "hf://org/repo/..%2fsecret",
            "hf://org/repo/..%2Fsecret",
            "hf://org/repo/%2e%2e%2fsecret",
            "hf://org/repo/%2E%2E%2Fsecret",
            "hf://org/repo/a%2f../secret",
            "hf://org/repo/..%5csecret",
            "hf://org/repo/..%5Csecret",
            "hf://org%2f..%2f/repo/file.bin",
            "hf://org/repo%5c/file.bin",
            "hf://org?x=1/repo/file.bin",
            "hf://org/repo#frag/file.bin",
            "hf://../repo/file.bin",
        ];
        for bad in rejected {
            assert!(
                validate_asset_url(bad).is_err(),
                "expected rejection for asset URL: {bad:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn validate_asset_url_rejects_percent_encoded_separator_traversals() {
        let bypasses = [
            "https://example.com/a/..%2fsecret",
            "https://example.com/a/..%2Fsecret",
            "https://example.com/a%2f../secret",
            "https://example.com/a%2F../secret",
            "https://example.com/a/..%5csecret",
            "https://example.com/a/..%5Csecret",
            "https://example.com/a/..%252fsecret",
            "https://example.com/a/%252e%252e%252fsecret",
            "hf://org/repo/..%2fsecret",
            "hf://org/repo/..%2Fsecret",
            "hf://org/repo/%2e%2e%2fsecret",
            "hf://org/repo/%2E%2E%2Fsecret",
            "hf://org/repo/a%2f../secret",
            "hf://org/repo/..%5csecret",
            "hf://org/repo/..%5Csecret",
            "hf://org%2f..%2f/repo/file.bin",
            "hf://org/repo%5c/file.bin",
        ];
        for url in bypasses {
            assert_eq!(
                validate_asset_url(url).err().map(|err| err.code()),
                Some(ErrorCode::PathTraversalDenied),
                "expected PathTraversalDenied for encoded traversal URL: {url:?}"
            );
        }
    }

    #[test]
    fn validate_arxiv_id_matches_strict_ascii_grammar() -> Result<(), Box<dyn std::error::Error>> {
        for valid in [
            "2401.1234",
            "2401.12345",
            "2401.1234v1",
            "2401.12345v2",
            "1706.03762v10",
            "0000.0000",
        ] {
            assert_eq!(validate_arxiv_id(valid)?, valid);
        }

        let invalid = [
            "",
            "2401.123",
            "2401.123456",
            "240.12345",
            "24012.1234",
            "2401.1234v0",
            "2401.1234v01",
            "2401.1234v",
            "2401.1234V1",
            " 2401.12345",
            "2401.12345 ",
            "2401.12345\n",
            "2401..12345",
            "../2401.12345",
            "hep-th/9901001",
            "arxiv:2401.12345",
            "\u{0662}\u{0664}\u{0660}\u{0661}.\u{0661}\u{0662}\u{0663}\u{0664}\u{0665}",
            "\u{ff12}\u{ff14}\u{ff10}\u{ff11}.\u{ff11}\u{ff12}\u{ff13}\u{ff14}\u{ff15}",
        ];
        for bad in invalid {
            assert!(
                validate_arxiv_id(bad).is_err(),
                "expected rejection for arxiv_id: {bad:?}"
            );
        }
        assert_eq!(
            validate_arxiv_id("../2401.12345")
                .err()
                .map(|err| err.code()),
            Some(ErrorCode::PathTraversalDenied)
        );
        Ok(())
    }

    #[test]
    fn paper_spec_input_validation_enforces_mode_invariants()
    -> Result<(), Box<dyn std::error::Error>> {
        let base_import = PaperSpecInput {
            mode: PaperSpecMode::Import,
            doc_id: Some("paper_01".to_owned()),
            source_path: Some("papers/main.tex".to_owned()),
            arxiv_id: None,
            section_id: None,
            query: None,
            limit: None,
            exp_id: None,
        };
        base_import.validate()?;

        let arxiv_import = PaperSpecInput {
            source_path: None,
            arxiv_id: Some("2401.12345v2".to_owned()),
            ..base_import.clone()
        };
        arxiv_import.validate()?;

        let both_sources = PaperSpecInput {
            arxiv_id: Some("2401.12345".to_owned()),
            ..base_import.clone()
        };
        assert!(both_sources.validate().is_err());

        let neither_source = PaperSpecInput {
            source_path: None,
            arxiv_id: None,
            ..base_import.clone()
        };
        assert!(neither_source.validate().is_err());

        let traversal_source = PaperSpecInput {
            source_path: Some("../outside.tex".to_owned()),
            ..base_import.clone()
        };
        assert_eq!(
            traversal_source.validate().err().map(|err| err.code()),
            Some(ErrorCode::PathTraversalDenied)
        );

        let valid_section = PaperSpecInput {
            mode: PaperSpecMode::Section,
            doc_id: Some("2401.12345v2".to_owned()),
            source_path: None,
            arxiv_id: None,
            section_id: Some("sec:method".to_owned()),
            query: None,
            limit: None,
            exp_id: None,
        };
        valid_section.validate()?;

        let missing_section = PaperSpecInput {
            section_id: None,
            ..valid_section.clone()
        };
        assert!(missing_section.validate().is_err());

        let valid_search = PaperSpecInput {
            mode: PaperSpecMode::Search,
            doc_id: Some("paper_01".to_owned()),
            source_path: None,
            arxiv_id: None,
            section_id: None,
            query: Some("learning rate".to_owned()),
            limit: Some(10),
            exp_id: None,
        };
        valid_search.validate()?;

        let zero_limit = PaperSpecInput {
            limit: Some(0),
            ..valid_search.clone()
        };
        assert!(zero_limit.validate().is_err());

        let over_limit = PaperSpecInput {
            limit: Some(u32::try_from(MAX_PAPER_CLAIMS_PER_DOC + 1)?),
            ..valid_search
        };
        assert!(over_limit.validate().is_err());

        let valid_claims = PaperSpecInput {
            mode: PaperSpecMode::Claims,
            doc_id: Some("paper_01".to_owned()),
            source_path: None,
            arxiv_id: None,
            section_id: None,
            query: None,
            limit: Some(20),
            exp_id: Some(ExperimentId::new("exp_claim_01")?),
        };
        valid_claims.validate()?;

        let exp_on_sections = PaperSpecInput {
            mode: PaperSpecMode::Sections,
            ..valid_claims
        };
        assert!(exp_on_sections.validate().is_err());
        Ok(())
    }

    #[test]
    fn paper_spec_data_shrinks_monotonically_within_4096_bytes()
    -> Result<(), Box<dyn std::error::Error>> {
        let ws_id = WorkspaceId::new("paper_ws")?;
        let doc = PaperDocRecord {
            doc_id: "2401.12345v1".to_owned(),
            workspace_id: ws_id.clone(),
            source_kind: PaperSourceKind::Arxiv,
            source_ref: "2401.12345v1".to_owned(),
            title: Some(format!("Paper Title {}", "T".repeat(1200))),
            source_sha256: sha256_hex(b"tex"),
            chunk_count: 64,
            claim_count: 32,
            imported_at_ms: 1_700_000_000_000,
        };
        let mut sections = Vec::new();
        let mut hits = Vec::new();
        let mut tables = Vec::new();
        let mut claims = Vec::new();
        let mut verdicts = Vec::new();
        for idx in 0..40u32 {
            sections.push(PaperSectionView {
                chunk_id: format!("sec_{idx:02}"),
                ordinal: idx,
                label: Some(format!("sec:{idx}")),
                title: format!("Section {idx}"),
                excerpt: Some("E".repeat(180)),
                content: None,
                source_file: Some("main.tex".to_owned()),
                line_start: Some(idx * 10 + 1),
            });
            hits.push(PaperSearchHit {
                chunk_id: format!("hit_{idx:02}"),
                kind: PaperChunkKind::Section,
                ordinal: idx,
                label: None,
                title: format!("Hit {idx}"),
                excerpt: "H".repeat(200),
            });
            tables.push(PaperTableView {
                chunk_id: format!("tab_{idx:02}"),
                ordinal: idx,
                label: Some(format!("tab:{idx}")),
                caption: format!("Table {idx}"),
                content: "C".repeat(400),
                source_file: Some("tables.tex".to_owned()),
                line_start: Some(idx + 1),
            });
            claims.push(PaperClaimRecord {
                claim_id: format!("claim_{idx:02}"),
                doc_id: "2401.12345v1".to_owned(),
                table_id: "tab_00".to_owned(),
                method_label: "Ours".to_owned(),
                metric_name: format!("acc_{idx}"),
                goal: GuardGoal::Max,
                expected_value: 0.91,
                tolerance: Some(0.01),
                unit: Some("%".to_owned()),
                dataset: Some("CIFAR-10".to_owned()),
                status: PaperClaimStatus::Unverified,
            });
            verdicts.push(ClaimVerdict {
                claim_id: format!("claim_{idx:02}"),
                table_id: "tab_00".to_owned(),
                method_label: "Ours".to_owned(),
                metric_name: format!("acc_{idx}"),
                goal: GuardGoal::Max,
                expected_value: 0.91,
                observed_value: Some(0.92),
                delta: Some(0.01),
                passed: true,
                status: PaperClaimStatus::Verified,
            });
        }

        let oversized = PaperSpecData {
            mode: PaperSpecMode::Section,
            doc: Some(doc.clone()),
            docs: vec![doc.clone(), doc],
            sections,
            section: Some(PaperSectionView {
                chunk_id: "sec_full".to_owned(),
                ordinal: 1,
                label: Some("sec:method".to_owned()),
                title: "Method".to_owned(),
                excerpt: Some("X".repeat(800)),
                content: Some("\u{6c49}".repeat(4_000)),
                source_file: Some("method.tex".to_owned()),
                line_start: Some(42),
            }),
            tables,
            claims,
            verdicts,
            hits,
            note: Some("N".repeat(2_000)),
            artifact_ref: Some(ArtifactRef::new("artifacts/paper_spec.json")?),
        };

        let bounded = ResponseEnvelope::ok(
            "paper_spec",
            RequestId::new("req_paper_shrink_01")?,
            oversized.clone(),
        )
        .into_bounded_json();
        assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed: ResponseEnvelope<PaperSpecData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        assert!(parsed.truncated);
        assert_eq!(
            parsed.truncation_meta.and_then(|m| m.artifact_ref),
            Some(ArtifactRef::new("artifacts/paper_spec.json")?)
        );

        let mut probe = oversized;
        let mut prev_len = serde_json::to_string(&probe)?.len();
        let mut steps = 0usize;
        while probe.shrink_step().is_some() {
            let next_len = serde_json::to_string(&probe)?.len();
            assert!(
                next_len < prev_len,
                "shrink_step must strictly reduce serialized size (prev={prev_len}, next={next_len})"
            );
            prev_len = next_len;
            steps += 1;
            assert!(steps < 1024, "shrink_step loop exceeded safe bound");
        }
        assert!(probe.shrink_step().is_none());

        let chunk = PaperChunkRecord {
            chunk_id: "eq_01".to_owned(),
            doc_id: "2401.12345v1".to_owned(),
            kind: PaperChunkKind::Equation,
            ordinal: 3,
            label: Some("eq:loss".to_owned()),
            title: "Objective".to_owned(),
            content: "L = x + y".to_owned(),
            source_file: Some("main.tex".to_owned()),
            line_start: Some(99),
        };
        assert_eq!(
            serde_json::from_str::<PaperChunkRecord>(&serde_json::to_string(&chunk)?)?,
            chunk
        );

        let single_large_section = PaperSpecData {
            mode: PaperSpecMode::Section,
            doc: None,
            docs: Vec::new(),
            sections: Vec::new(),
            section: Some(PaperSectionView {
                chunk_id: "sec_01".to_owned(),
                ordinal: 1,
                label: Some("sec:setup".to_owned()),
                title: "Experimental Setup".to_owned(),
                excerpt: None,
                content: Some("\u{1f680}".repeat(2_500)),
                source_file: Some("setup.tex".to_owned()),
                line_start: Some(12),
            }),
            tables: Vec::new(),
            claims: Vec::new(),
            verdicts: Vec::new(),
            hits: Vec::new(),
            note: None,
            artifact_ref: None,
        };
        let bounded_section = ResponseEnvelope::ok(
            "paper_spec",
            RequestId::new("req_paper_section_half")?,
            single_large_section,
        )
        .into_bounded_json();
        assert!(bounded_section.len() <= MAX_ENVELOPE_BYTES);
        let parsed_section: ResponseEnvelope<PaperSpecData> =
            serde_json::from_str(bounded_section.as_str())?;
        assert_eq!(parsed_section.status, EnvelopeStatus::Ok);
        assert!(parsed_section.truncated);
        let preserved = parsed_section
            .data
            .and_then(|d| d.section)
            .and_then(|s| s.content)
            .ok_or("expected preserved truncated section content")?;
        assert!(!preserved.is_empty());

        for (raw, kind) in [
            ("local_tex", PaperSourceKind::LocalTex),
            ("local_tar_gz", PaperSourceKind::LocalTarGz),
            ("arxiv", PaperSourceKind::Arxiv),
        ] {
            assert_eq!(kind.as_str(), raw);
            assert_eq!(kind.to_string(), raw);
            assert_eq!(raw.parse::<PaperSourceKind>()?, kind);
        }
        for (raw, kind) in [
            ("section", PaperChunkKind::Section),
            ("equation", PaperChunkKind::Equation),
            ("table", PaperChunkKind::Table),
        ] {
            assert_eq!(kind.as_str(), raw);
            assert_eq!(kind.to_string(), raw);
            assert_eq!(raw.parse::<PaperChunkKind>()?, kind);
        }
        for (raw, status) in [
            ("unverified", PaperClaimStatus::Unverified),
            ("verified", PaperClaimStatus::Verified),
            ("failed", PaperClaimStatus::Failed),
        ] {
            assert_eq!(status.as_str(), raw);
            assert_eq!(status.to_string(), raw);
            assert_eq!(raw.parse::<PaperClaimStatus>()?, status);
        }
        for (raw, mode) in [
            ("import", PaperSpecMode::Import),
            ("sections", PaperSpecMode::Sections),
            ("section", PaperSpecMode::Section),
            ("tables", PaperSpecMode::Tables),
            ("claims", PaperSpecMode::Claims),
            ("search", PaperSpecMode::Search),
        ] {
            assert_eq!(mode.as_str(), raw);
            assert_eq!(mode.to_string(), raw);
            assert_eq!(raw.parse::<PaperSpecMode>()?, mode);
        }
        Ok(())
    }
}
