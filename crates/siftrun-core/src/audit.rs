use std::fmt;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::str::FromStr;

use crate::constants::{AUDIT_SUMMARY_SCHEMA_VERSION, MAX_AUDIT_FINDINGS_INLINE};
use crate::error::CoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditMode {
    DeterministicStatic,
}

impl AuditMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeterministicStatic => "deterministic_static",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AuditRequest {
    pub workspace_root: PathBuf,
    pub target_paths: Vec<PathBuf>,
    pub mode: AuditMode,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditVerdict {
    Pass,
    Warn,
    Fail,
    Unavailable,
}

impl AuditVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Warn => "warn",
            Self::Fail => "fail",
            Self::Unavailable => "unavailable",
        }
    }
}

impl fmt::Display for AuditVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AuditVerdict {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "pass" => Ok(Self::Pass),
            "warn" => Ok(Self::Warn),
            "fail" => Ok(Self::Fail),
            "unavailable" => Ok(Self::Unavailable),
            other => Err(CoreError::InvalidInput(format!(
                "unknown audit verdict: {other}"
            ))),
        }
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum AuditSeverity {
    Info,
    Warning,
    Critical,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AuditFinding {
    pub rule_id: String,
    pub severity: AuditSeverity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AuditSummary {
    pub schema_version: u32,
    pub auditor_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auditor_version: Option<String>,
    pub verdict: AuditVerdict,
    pub findings_total: u32,
    pub findings: Vec<AuditFinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degraded_reason: Option<String>,
    pub duration_ms: u64,
}

impl AuditSummary {
    pub fn unavailable(
        auditor_id: impl Into<String>,
        reason: impl Into<String>,
        duration_ms: u64,
    ) -> Self {
        Self {
            schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
            auditor_id: auditor_id.into(),
            auditor_version: None,
            verdict: AuditVerdict::Unavailable,
            findings_total: 0,
            findings: Vec::new(),
            degraded_reason: Some(reason.into()),
            duration_ms,
        }
    }

    pub fn clamp_findings(&mut self) {
        self.findings.sort_by_key(|a| std::cmp::Reverse(a.severity));
        if self.findings.len() > MAX_AUDIT_FINDINGS_INLINE {
            self.findings.truncate(MAX_AUDIT_FINDINGS_INLINE);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AuditorStatus {
    pub auditor_id: String,
    pub available: bool,
    pub mode: String,
}

pub trait PaperAuditor: Send + Sync {
    fn auditor_id(&self) -> &'static str;

    fn is_available(&self) -> bool {
        true
    }

    fn audit<'a>(
        &'a self,
        request: &'a AuditRequest,
    ) -> Pin<Box<dyn Future<Output = Result<AuditSummary, CoreError>> + Send + 'a>>;
}
