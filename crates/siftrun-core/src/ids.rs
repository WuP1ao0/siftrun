use std::collections::BTreeMap;
use std::fmt;

use crate::constants::{
    MAX_ARTIFACT_REF_LEN, MAX_ENV_ENTRIES, MAX_ENV_ENTRY_BYTES, MAX_ID_LEN, MAX_NAME_LEN,
    MAX_TIMEOUT_SECS,
};
use crate::error::CoreError;

fn validate_identifier(kind: &str, value: &str) -> Result<(), CoreError> {
    if value.is_empty() {
        return Err(CoreError::InvalidInput(format!("{kind} must not be empty")));
    }
    if value.len() > MAX_ID_LEN {
        return Err(CoreError::InvalidInput(format!(
            "{kind} length {} exceeds limit {MAX_ID_LEN}",
            value.len()
        )));
    }
    if value.contains("..") || value.contains('/') || value.contains('\\') {
        return Err(CoreError::PathTraversalDenied(format!(
            "{kind} contains forbidden path sequence"
        )));
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(CoreError::InvalidInput(format!(
            "{kind} must contain only ASCII alphanumeric, '-', or '_'"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
#[serde(transparent)]
pub struct WorkspaceId(String);

impl WorkspaceId {
    pub fn new(value: impl Into<String>) -> Result<Self, CoreError> {
        Self::try_from(value.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_inner(self) -> String {
        self.0
    }
}

impl TryFrom<String> for WorkspaceId {
    type Error = CoreError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        validate_identifier("workspace_id", &value)?;
        Ok(Self(value))
    }
}

impl TryFrom<&str> for WorkspaceId {
    type Error = CoreError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::try_from(value.to_owned())
    }
}

impl core::str::FromStr for WorkspaceId {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::try_from(value.to_owned())
    }
}

impl AsRef<str> for WorkspaceId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for WorkspaceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> serde::Deserialize<'de> for WorkspaceId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::try_from(raw).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
#[serde(transparent)]
pub struct ExperimentId(String);

impl ExperimentId {
    pub fn new(value: impl Into<String>) -> Result<Self, CoreError> {
        Self::try_from(value.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_inner(self) -> String {
        self.0
    }
}

impl TryFrom<String> for ExperimentId {
    type Error = CoreError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        validate_identifier("exp_id", &value)?;
        Ok(Self(value))
    }
}

impl TryFrom<&str> for ExperimentId {
    type Error = CoreError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::try_from(value.to_owned())
    }
}

impl core::str::FromStr for ExperimentId {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::try_from(value.to_owned())
    }
}

impl AsRef<str> for ExperimentId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for ExperimentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> serde::Deserialize<'de> for ExperimentId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::try_from(raw).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
#[serde(transparent)]
pub struct RequestId(String);

impl RequestId {
    pub fn new(value: impl Into<String>) -> Result<Self, CoreError> {
        Self::try_from(value.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_inner(self) -> String {
        self.0
    }
}

impl TryFrom<String> for RequestId {
    type Error = CoreError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        validate_identifier("request_id", &value)?;
        Ok(Self(value))
    }
}

impl TryFrom<&str> for RequestId {
    type Error = CoreError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::try_from(value.to_owned())
    }
}

impl core::str::FromStr for RequestId {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::try_from(value.to_owned())
    }
}

impl AsRef<str> for RequestId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> serde::Deserialize<'de> for RequestId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::try_from(raw).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
#[serde(transparent)]
pub struct ArtifactRef(String);

impl ArtifactRef {
    pub fn new(value: impl Into<String>) -> Result<Self, CoreError> {
        Self::try_from(value.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_inner(self) -> String {
        self.0
    }
}

impl TryFrom<String> for ArtifactRef {
    type Error = CoreError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        if value.is_empty() {
            return Err(CoreError::InvalidInput(
                "artifact_ref must not be empty".to_owned(),
            ));
        }
        if value.len() > MAX_ARTIFACT_REF_LEN {
            return Err(CoreError::InvalidInput(format!(
                "artifact_ref length {} exceeds limit {MAX_ARTIFACT_REF_LEN}",
                value.len()
            )));
        }
        if value.contains('\0') {
            return Err(CoreError::InvalidInput(
                "artifact_ref must not contain NUL byte".to_owned(),
            ));
        }
        let normalized = validate_relative_path(&value)?;
        if normalized == "." {
            return Err(CoreError::InvalidInput(
                "artifact_ref must refer to a relative file path".to_owned(),
            ));
        }
        if !normalized
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.' || b == b'/')
        {
            return Err(CoreError::InvalidInput(
                "artifact_ref contains unsupported character".to_owned(),
            ));
        }
        Ok(Self(normalized))
    }
}

impl TryFrom<&str> for ArtifactRef {
    type Error = CoreError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::try_from(value.to_owned())
    }
}

impl core::str::FromStr for ArtifactRef {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::try_from(value.to_owned())
    }
}

impl AsRef<str> for ArtifactRef {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for ArtifactRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> serde::Deserialize<'de> for ArtifactRef {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::try_from(raw).map_err(serde::de::Error::custom)
    }
}

pub fn validate_relative_path(raw: &str) -> Result<String, CoreError> {
    if raw.contains('\0') {
        return Err(CoreError::InvalidInput(
            "relative path must not contain NUL byte".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Ok(".".to_owned());
    }
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        return Err(CoreError::PathTraversalDenied(format!(
            "absolute path is not allowed: {trimmed}"
        )));
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' {
        return Err(CoreError::PathTraversalDenied(format!(
            "drive-prefixed path is not allowed: {trimmed}"
        )));
    }
    let mut parts = Vec::new();
    for segment in trimmed.split(['/', '\\']) {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            return Err(CoreError::PathTraversalDenied(format!(
                "parent traversal segment is not allowed: {trimmed}"
            )));
        }
        if segment.contains(':') {
            return Err(CoreError::PathTraversalDenied(format!(
                "colon in path segment is not allowed: {trimmed}"
            )));
        }
        parts.push(segment);
    }
    if parts.is_empty() {
        Ok(".".to_owned())
    } else {
        Ok(parts.join("/"))
    }
}

pub fn validate_experiment_name(name: &str) -> Result<&str, CoreError> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(CoreError::InvalidInput(
            "experiment name must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_NAME_LEN {
        return Err(CoreError::InvalidInput(format!(
            "experiment name exceeds limit {MAX_NAME_LEN}"
        )));
    }
    if trimmed.chars().any(|c| c.is_control()) {
        return Err(CoreError::InvalidInput(
            "experiment name must not contain control characters".to_owned(),
        ));
    }
    Ok(trimmed)
}

pub fn validate_timeout_secs(timeout_secs: u64) -> Result<u64, CoreError> {
    if timeout_secs == 0 || timeout_secs > MAX_TIMEOUT_SECS {
        return Err(CoreError::InvalidInput(format!(
            "timeout_secs {timeout_secs} must be within 1..={MAX_TIMEOUT_SECS}"
        )));
    }
    Ok(timeout_secs)
}

pub fn validate_env_map(env: &BTreeMap<String, String>) -> Result<(), CoreError> {
    if env.len() > MAX_ENV_ENTRIES {
        return Err(CoreError::InvalidInput(format!(
            "env entry count {} exceeds limit {MAX_ENV_ENTRIES}",
            env.len()
        )));
    }
    for (k, v) in env {
        if k.is_empty() || k.contains('=') || k.contains('\0') || v.contains('\0') {
            return Err(CoreError::InvalidInput(format!(
                "invalid environment variable key or value for {k}"
            )));
        }
        if k.len().saturating_add(v.len()) > MAX_ENV_ENTRY_BYTES {
            return Err(CoreError::InvalidInput(format!(
                "environment variable {k} exceeds {MAX_ENV_ENTRY_BYTES} byte limit"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ArtifactRef, ExperimentId, RequestId, WorkspaceId};
    use crate::error::CoreError;

    macro_rules! assert_parse_matches_try_from {
        ($id:ident, $inputs:expr) => {
            for input in $inputs {
                let parsed = input.parse::<$id>();
                let converted = $id::try_from(*input);
                assert_eq!(parsed, converted, "mismatch for input: {input}");
            }
        };
    }

    macro_rules! assert_identifier_from_str {
        ($id:ident, $kind:literal) => {{
            let valid = ["workspace_01", "abc-DEF_123"];
            let traversal = ["../escape", "a/b", "a\\b"];
            let invalid = ["bad name", "bad$name", "é"];
            assert_parse_matches_try_from!($id, &valid);
            assert_parse_matches_try_from!($id, &[""]);
            assert_parse_matches_try_from!($id, &traversal);
            assert_parse_matches_try_from!($id, &invalid);
            for input in valid {
                assert!($id::try_from(input).is_ok(), "expected valid: {input}");
                assert_eq!(input.parse::<$id>(), $id::try_from(input));
            }
            assert_eq!(
                "".parse::<$id>(),
                Err(CoreError::InvalidInput(
                    concat!($kind, " must not be empty").to_owned()
                ))
            );
            for input in traversal {
                assert_eq!(
                    input.parse::<$id>(),
                    Err(CoreError::PathTraversalDenied(
                        concat!($kind, " contains forbidden path sequence").to_owned()
                    ))
                );
            }
            for input in invalid {
                assert_eq!(
                    input.parse::<$id>(),
                    Err(CoreError::InvalidInput(
                        concat!($kind, " must contain only ASCII alphanumeric, '-', or '_'")
                            .to_owned()
                    ))
                );
            }
        }};
    }

    #[test]
    fn workspace_id_from_str_matches_try_from() {
        assert_identifier_from_str!(WorkspaceId, "workspace_id");
    }

    #[test]
    fn experiment_id_from_str_matches_try_from() {
        assert_identifier_from_str!(ExperimentId, "exp_id");
    }

    #[test]
    fn request_id_from_str_matches_try_from() {
        assert_identifier_from_str!(RequestId, "request_id");
    }

    #[test]
    fn artifact_ref_from_str_matches_try_from() {
        let valid = ["artifacts/run.json", "report.txt", "a_b-c.txt"];
        let traversal = ["../escape", "a/../b", "/abs/path"];
        let invalid = ["", "bad name", "bad$name", "é"];
        assert_parse_matches_try_from!(ArtifactRef, &valid);
        assert_parse_matches_try_from!(ArtifactRef, &traversal);
        assert_parse_matches_try_from!(ArtifactRef, &invalid);
        for input in valid {
            assert!(
                ArtifactRef::try_from(input).is_ok(),
                "expected valid: {input}"
            );
            assert_eq!(input.parse::<ArtifactRef>(), ArtifactRef::try_from(input));
        }
        assert_eq!(
            "".parse::<ArtifactRef>(),
            Err(CoreError::InvalidInput(
                "artifact_ref must not be empty".to_owned()
            ))
        );
        assert_eq!(
            "../escape".parse::<ArtifactRef>(),
            Err(CoreError::PathTraversalDenied(
                "parent traversal segment is not allowed: ../escape".to_owned()
            ))
        );
        assert_eq!(
            "/abs/path".parse::<ArtifactRef>(),
            Err(CoreError::PathTraversalDenied(
                "absolute path is not allowed: /abs/path".to_owned()
            ))
        );
        for input in ["bad name", "bad$name", "é"] {
            assert_eq!(
                input.parse::<ArtifactRef>(),
                Err(CoreError::InvalidInput(
                    "artifact_ref contains unsupported character".to_owned()
                ))
            );
        }
    }
}
