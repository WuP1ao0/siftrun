use std::fmt;
use std::str::FromStr;

use crate::constants::{
    MAX_ARTIFACT_DELTA_ENTRIES, MAX_ARTIFACT_EXCERPT_BYTES, MAX_ARTIFACT_REF_LEN,
    MAX_WORKSPACE_WALK_ENTRIES,
};
use crate::envelope::truncate_utf8_bytes;
use crate::error::CoreError;
use crate::ids::{ExperimentId, WorkspaceId, validate_relative_path};

const MAX_BOOKMARK_KEY_LEN: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactChangeKind {
    Created,
    Modified,
    Deleted,
    Present,
}

impl ArtifactChangeKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::Modified => "modified",
            Self::Deleted => "deleted",
            Self::Present => "present",
        }
    }
}

impl fmt::Display for ArtifactChangeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ArtifactChangeKind {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "created" => Ok(Self::Created),
            "modified" => Ok(Self::Modified),
            "deleted" => Ok(Self::Deleted),
            "present" => Ok(Self::Present),
            other => Err(CoreError::InvalidInput(format!(
                "unknown artifact change kind: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactEntry {
    pub path_rel: String,
    pub change_kind: ArtifactChangeKind,
    pub size_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtime_ms: Option<i64>,
    pub is_text: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_excerpt: Option<String>,
}

impl ArtifactEntry {
    pub fn validate(&self) -> Result<(), CoreError> {
        let normalized = validate_entry_path(&self.path_rel)?;
        if normalized != self.path_rel {
            return Err(CoreError::InvalidInput(
                "artifact path must be canonical normalized relative path".to_owned(),
            ));
        }
        if let Some(sha256) = &self.sha256
            && (sha256.len() != 64 || !sha256.bytes().all(|byte| byte.is_ascii_hexdigit()))
        {
            return Err(CoreError::InvalidInput(
                "artifact sha256 must be 64 hexadecimal characters".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn normalize_and_cap(&mut self) -> Result<(), CoreError> {
        let normalized = validate_entry_path(&self.path_rel)?;
        self.path_rel = normalized;
        if let Some(sha256) = &self.sha256
            && (sha256.len() != 64 || !sha256.bytes().all(|byte| byte.is_ascii_hexdigit()))
        {
            return Err(CoreError::InvalidInput(
                "artifact sha256 must be 64 hexadecimal characters".to_owned(),
            ));
        }
        if self.is_text {
            if let Some(excerpt) = self.text_excerpt.as_mut()
                && excerpt.len() > MAX_ARTIFACT_EXCERPT_BYTES
            {
                *excerpt = truncate_utf8_bytes(excerpt, MAX_ARTIFACT_EXCERPT_BYTES);
            }
        } else {
            self.text_excerpt = None;
        }
        Ok(())
    }
}

fn validate_entry_path(raw: &str) -> Result<String, CoreError> {
    if raw.chars().any(char::is_control) {
        return Err(CoreError::InvalidInput(
            "artifact path must not contain control characters".to_owned(),
        ));
    }
    let normalized = validate_relative_path(raw)?;
    if normalized == "." {
        return Err(CoreError::InvalidInput(
            "artifact path_rel must refer to a relative file path".to_owned(),
        ));
    }
    Ok(normalized)
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactDelta {
    pub exp_id: ExperimentId,
    pub entries: Vec<ArtifactEntry>,
    pub total_bytes_delta: i64,
    pub walk_truncated: bool,
    pub omitted_entries: u32,
}

impl ArtifactDelta {
    pub fn validate(&self) -> Result<(), CoreError> {
        for entry in &self.entries {
            entry.validate()?;
        }
        Ok(())
    }

    pub fn enforce_entry_budget(&mut self) -> u32 {
        if self.entries.len() <= MAX_ARTIFACT_DELTA_ENTRIES {
            return 0;
        }
        let overflow = self.entries.len() - MAX_ARTIFACT_DELTA_ENTRIES;
        self.entries.truncate(MAX_ARTIFACT_DELTA_ENTRIES);
        let added = u32::try_from(overflow).unwrap_or(u32::MAX);
        self.omitted_entries = self.omitted_entries.saturating_add(added);
        added
    }

    pub fn normalize_and_cap(&mut self) -> Result<(), CoreError> {
        for entry in &mut self.entries {
            entry.normalize_and_cap()?;
        }
        self.entries.sort_by(|left, right| {
            left.path_rel
                .cmp(&right.path_rel)
                .then_with(|| left.change_kind.as_str().cmp(right.change_kind.as_str()))
        });
        self.enforce_entry_budget();
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CaptureArtifactsSpec {
    #[serde(default)]
    pub globs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_entries: Option<u32>,
}

impl CaptureArtifactsSpec {
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.globs.len() > MAX_ARTIFACT_DELTA_ENTRIES {
            return Err(CoreError::InvalidInput(format!(
                "capture globs count {} exceeds limit {MAX_ARTIFACT_DELTA_ENTRIES}",
                self.globs.len()
            )));
        }
        for glob in &self.globs {
            if glob.is_empty() {
                return Err(CoreError::InvalidInput(
                    "capture glob must not be empty".to_owned(),
                ));
            }
            if glob.len() > MAX_ARTIFACT_REF_LEN {
                return Err(CoreError::InvalidInput(format!(
                    "capture glob length {} exceeds limit {MAX_ARTIFACT_REF_LEN}",
                    glob.len()
                )));
            }
            if glob.contains('\0') || glob.chars().any(char::is_control) {
                return Err(CoreError::InvalidInput(
                    "capture glob must not contain control characters".to_owned(),
                ));
            }
        }
        if let Some(max_entries) = self.max_entries {
            if max_entries == 0 {
                return Err(CoreError::InvalidInput(
                    "capture max_entries must be greater than zero".to_owned(),
                ));
            }
            let limit = usize::try_from(max_entries).unwrap_or(usize::MAX);
            if limit > MAX_WORKSPACE_WALK_ENTRIES {
                return Err(CoreError::InvalidInput(format!(
                    "capture max_entries {max_entries} exceeds limit {MAX_WORKSPACE_WALK_ENTRIES}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReproBookmarkKind {
    BestRun,
    Pin,
    Note,
    ReproBrief,
    ClaimBinding,
}

impl ReproBookmarkKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BestRun => "best_run",
            Self::Pin => "pin",
            Self::Note => "note",
            Self::ReproBrief => "repro_brief",
            Self::ClaimBinding => "claim_binding",
        }
    }
}

impl fmt::Display for ReproBookmarkKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ReproBookmarkKind {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "best_run" => Ok(Self::BestRun),
            "pin" => Ok(Self::Pin),
            "note" => Ok(Self::Note),
            "repro_brief" => Ok(Self::ReproBrief),
            "claim_binding" => Ok(Self::ClaimBinding),
            other => Err(CoreError::InvalidInput(format!(
                "unknown repro bookmark kind: {other}"
            ))),
        }
    }
}

fn default_payload_json() -> String {
    "{}".to_owned()
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ReproBookmark {
    pub workspace_id: WorkspaceId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_id: Option<ExperimentId>,
    pub kind: ReproBookmarkKind,
    pub bookmark_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default = "default_payload_json")]
    pub payload_json: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

impl ReproBookmark {
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.bookmark_key.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "bookmark_key must not be empty".to_owned(),
            ));
        }
        if self.bookmark_key.len() > MAX_BOOKMARK_KEY_LEN {
            return Err(CoreError::InvalidInput(format!(
                "bookmark_key length {} exceeds limit {MAX_BOOKMARK_KEY_LEN}",
                self.bookmark_key.len()
            )));
        }
        if self.bookmark_key.chars().any(char::is_control) {
            return Err(CoreError::InvalidInput(
                "bookmark_key must not contain control characters".to_owned(),
            ));
        }
        if let Some(note) = &self.note
            && note.contains('\0')
        {
            return Err(CoreError::InvalidInput(
                "bookmark note must not contain NUL byte".to_owned(),
            ));
        }
        serde_json::from_str::<serde_json::Value>(&self.payload_json).map_err(|_| {
            CoreError::InvalidInput("bookmark payload_json must be valid JSON".to_owned())
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ArtifactChangeKind, ArtifactDelta, ArtifactEntry, CaptureArtifactsSpec, ReproBookmark,
        ReproBookmarkKind,
    };
    use crate::constants::{MAX_ARTIFACT_DELTA_ENTRIES, MAX_ARTIFACT_EXCERPT_BYTES};
    use crate::error::ErrorCode;
    use crate::hash::sha256_hex;
    use crate::ids::{ExperimentId, WorkspaceId};

    fn entry(path_rel: &str, change_kind: ArtifactChangeKind) -> ArtifactEntry {
        ArtifactEntry {
            path_rel: path_rel.to_owned(),
            change_kind,
            size_bytes: 128,
            sha256: None,
            mtime_ms: None,
            is_text: true,
            text_excerpt: None,
        }
    }

    #[test]
    fn artifact_types_round_trip_and_skip_optional_fields() -> Result<(), Box<dyn std::error::Error>>
    {
        let minimal = entry("runs/exp_01/out.txt", ArtifactChangeKind::Created);
        let minimal_json = serde_json::to_string(&minimal)?;
        assert!(!minimal_json.contains("\"sha256\""));
        assert!(!minimal_json.contains("\"mtime_ms\""));
        assert!(!minimal_json.contains("\"text_excerpt\""));
        assert_eq!(
            serde_json::from_str::<ArtifactEntry>(&minimal_json)?,
            minimal
        );

        let mut populated = entry("runs/exp_01/out.txt", ArtifactChangeKind::Modified);
        populated.sha256 = Some(sha256_hex(b"payload"));
        populated.mtime_ms = Some(1_700_000_000_000);
        populated.text_excerpt = Some("loss=0.1".to_owned());
        let populated_json = serde_json::to_string(&populated)?;
        assert!(populated_json.contains("\"sha256\""));
        assert!(populated_json.contains("\"mtime_ms\":1700000000000"));
        assert!(populated_json.contains("\"text_excerpt\":\"loss=0.1\""));
        assert_eq!(
            serde_json::from_str::<ArtifactEntry>(&populated_json)?,
            populated
        );

        let delta = ArtifactDelta {
            exp_id: ExperimentId::new("exp_delta_01")?,
            entries: vec![minimal, populated],
            total_bytes_delta: -64,
            walk_truncated: false,
            omitted_entries: 2,
        };
        delta.validate()?;
        let delta_json = serde_json::to_string(&delta)?;
        assert_eq!(serde_json::from_str::<ArtifactDelta>(&delta_json)?, delta);

        let spec = CaptureArtifactsSpec {
            globs: vec!["*.pt".to_owned(), "logs/*.txt".to_owned()],
            max_entries: Some(64),
        };
        spec.validate()?;
        assert_eq!(
            serde_json::from_str::<CaptureArtifactsSpec>(&serde_json::to_string(&spec)?,)?,
            spec
        );
        let default_spec: CaptureArtifactsSpec = serde_json::from_str("{}")?;
        assert!(default_spec.globs.is_empty());
        assert_eq!(default_spec.max_entries, None);
        assert!(!serde_json::to_string(&default_spec)?.contains("max_entries"));
        Ok(())
    }

    #[test]
    fn change_kind_and_bookmark_kind_parse_and_display() -> Result<(), Box<dyn std::error::Error>> {
        for (raw, kind) in [
            ("created", ArtifactChangeKind::Created),
            ("modified", ArtifactChangeKind::Modified),
            ("deleted", ArtifactChangeKind::Deleted),
            ("present", ArtifactChangeKind::Present),
        ] {
            assert_eq!(kind.as_str(), raw);
            assert_eq!(raw.parse::<ArtifactChangeKind>()?, kind);
            assert_eq!(kind.to_string(), raw);
            assert_eq!(serde_json::to_string(&kind)?, format!("\"{raw}\""));
            assert_eq!(
                serde_json::from_str::<ArtifactChangeKind>(&format!("\"{raw}\""))?,
                kind
            );
        }
        assert_eq!(
            "unknown"
                .parse::<ArtifactChangeKind>()
                .err()
                .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
        assert!(serde_json::from_str::<ArtifactChangeKind>("\"unknown\"").is_err());

        for (raw, kind) in [
            ("best_run", ReproBookmarkKind::BestRun),
            ("pin", ReproBookmarkKind::Pin),
            ("note", ReproBookmarkKind::Note),
            ("repro_brief", ReproBookmarkKind::ReproBrief),
            ("claim_binding", ReproBookmarkKind::ClaimBinding),
        ] {
            assert_eq!(kind.as_str(), raw);
            assert_eq!(raw.parse::<ReproBookmarkKind>()?, kind);
            assert_eq!(kind.to_string(), raw);
            assert_eq!(serde_json::to_string(&kind)?, format!("\"{raw}\""));
            assert_eq!(
                serde_json::from_str::<ReproBookmarkKind>(&format!("\"{raw}\""))?,
                kind
            );
        }
        assert_eq!(
            "audit_delivered"
                .parse::<ReproBookmarkKind>()
                .err()
                .map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
        assert!(serde_json::from_str::<ReproBookmarkKind>("\"audit_delivered\"").is_err());
        Ok(())
    }

    #[test]
    fn artifact_paths_reject_traversal_and_normalize_separators()
    -> Result<(), Box<dyn std::error::Error>> {
        for (bad, expected_code) in [
            ("../secret.txt", ErrorCode::PathTraversalDenied),
            ("runs/../../secret.txt", ErrorCode::PathTraversalDenied),
            ("/etc/shadow", ErrorCode::PathTraversalDenied),
            ("C:\\Windows\\System32", ErrorCode::PathTraversalDenied),
            (
                "\\\\server\\share\\file.txt",
                ErrorCode::PathTraversalDenied,
            ),
            ("", ErrorCode::InvalidInput),
            (".", ErrorCode::InvalidInput),
        ] {
            let mut candidate = entry(bad, ArtifactChangeKind::Present);
            assert_eq!(
                candidate.normalize_and_cap().err().map(|err| err.code()),
                Some(expected_code),
                "unexpected result for path: {bad}"
            );
            assert_eq!(
                candidate.validate().err().map(|err| err.code()),
                Some(expected_code),
                "unexpected validate result for path: {bad}"
            );
        }

        let mut windows_path = entry("runs\\exp_01\\model.bin", ArtifactChangeKind::Created);
        windows_path.normalize_and_cap()?;
        assert_eq!(windows_path.path_rel, "runs/exp_01/model.bin");

        let mut bad_sha = entry("runs/exp_01/model.bin", ArtifactChangeKind::Created);
        bad_sha.sha256 = Some("not-a-sha".to_owned());
        assert_eq!(
            bad_sha.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
        bad_sha.sha256 = Some(sha256_hex(b"ok"));
        bad_sha.validate()?;
        Ok(())
    }

    #[test]
    fn artifact_paths_reject_controls_and_traversal_in_validate_and_normalize()
    -> Result<(), Box<dyn std::error::Error>> {
        for (bad, expected_code) in [
            ("..", ErrorCode::PathTraversalDenied),
            ("../secret", ErrorCode::PathTraversalDenied),
            ("C:/x", ErrorCode::PathTraversalDenied),
            ("runs/a\u{0000}b.txt", ErrorCode::InvalidInput),
            ("\u{0001}", ErrorCode::InvalidInput),
            ("\u{0001}/etc/passwd", ErrorCode::InvalidInput),
            ("runs/exp_01/out\n.txt", ErrorCode::InvalidInput),
            ("runs/exp_01/out\r.txt", ErrorCode::InvalidInput),
            ("runs/exp_01/out\t.txt", ErrorCode::InvalidInput),
            ("runs/exp_01/\u{001b}[31mred.txt", ErrorCode::InvalidInput),
            ("runs/exp_01/a\u{007f}b.txt", ErrorCode::InvalidInput),
            ("\nruns/exp_01/out.txt", ErrorCode::InvalidInput),
        ] {
            let mut candidate = entry(bad, ArtifactChangeKind::Present);
            assert_eq!(
                candidate.validate().err().map(|err| err.code()),
                Some(expected_code),
                "validate accepted or misclassified path: {bad:?}"
            );
            assert_eq!(
                candidate.normalize_and_cap().err().map(|err| err.code()),
                Some(expected_code),
                "normalize_and_cap accepted or misclassified path: {bad:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn artifact_paths_validate_requires_canonical_and_normalize_repairs_layout()
    -> Result<(), Box<dyn std::error::Error>> {
        for (raw, normalized) in [
            ("a\\b", "a/b"),
            ("runs/./exp_01/out.txt", "runs/exp_01/out.txt"),
            ("runs//out.txt", "runs/out.txt"),
            ("  runs/out.txt  ", "runs/out.txt"),
        ] {
            let mut candidate = entry(raw, ArtifactChangeKind::Created);
            assert_eq!(
                candidate.validate().err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput),
                "validate accepted non-canonical path: {raw:?}"
            );
            candidate.normalize_and_cap()?;
            assert_eq!(
                candidate.path_rel, normalized,
                "unexpected normalization for {raw:?}"
            );
            candidate.validate()?;
        }
        Ok(())
    }

    #[test]
    fn excerpt_and_delta_entries_are_capped_deterministically()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut text_entry = entry("runs/exp_01/log.txt", ArtifactChangeKind::Modified);
        text_entry.text_excerpt = Some("\u{6c49}".repeat(40_000));
        text_entry.normalize_and_cap()?;
        let excerpt = text_entry
            .text_excerpt
            .as_ref()
            .ok_or("expected truncated excerpt")?;
        assert!(excerpt.len() <= MAX_ARTIFACT_EXCERPT_BYTES);
        assert_eq!(excerpt.chars().count(), MAX_ARTIFACT_EXCERPT_BYTES / 3);
        assert!(excerpt.chars().all(|ch| ch == '\u{6c49}'));

        let mut binary_entry = entry("runs/exp_01/weights.bin", ArtifactChangeKind::Created);
        binary_entry.is_text = false;
        binary_entry.text_excerpt = Some("should-be-cleared".to_owned());
        binary_entry.normalize_and_cap()?;
        assert_eq!(binary_entry.text_excerpt, None);

        let mut delta_entries = Vec::with_capacity(200);
        for idx in (0..200usize).rev() {
            delta_entries.push(entry(
                &format!("runs/exp_01/f{idx:03}.txt"),
                ArtifactChangeKind::Created,
            ));
        }
        let mut delta = ArtifactDelta {
            exp_id: ExperimentId::new("exp_delta_cap")?,
            entries: delta_entries,
            total_bytes_delta: 25_600,
            walk_truncated: false,
            omitted_entries: 0,
        };
        delta.normalize_and_cap()?;
        assert_eq!(delta.entries.len(), MAX_ARTIFACT_DELTA_ENTRIES);
        assert_eq!(
            delta.omitted_entries,
            (200 - MAX_ARTIFACT_DELTA_ENTRIES) as u32
        );
        assert_eq!(delta.entries[0].path_rel, "runs/exp_01/f000.txt");
        assert_eq!(
            delta.entries[MAX_ARTIFACT_DELTA_ENTRIES - 1].path_rel,
            "runs/exp_01/f127.txt"
        );
        assert_eq!(delta.enforce_entry_budget(), 0);
        let mut again = delta.clone();
        again.omitted_entries = u32::MAX;
        assert_eq!(again.enforce_entry_budget(), 0);
        Ok(())
    }

    #[test]
    fn capture_spec_and_bookmark_validation_reject_invalid_inputs()
    -> Result<(), Box<dyn std::error::Error>> {
        assert!(
            CaptureArtifactsSpec {
                globs: vec![String::new()],
                max_entries: None,
            }
            .validate()
            .is_err()
        );
        assert!(
            CaptureArtifactsSpec {
                globs: Vec::new(),
                max_entries: Some(0),
            }
            .validate()
            .is_err()
        );
        assert!(
            CaptureArtifactsSpec {
                globs: Vec::new(),
                max_entries: Some(20_001),
            }
            .validate()
            .is_err()
        );
        assert!(
            CaptureArtifactsSpec {
                globs: vec!["a".repeat(257)],
                max_entries: None,
            }
            .validate()
            .is_err()
        );

        let mut bookmark = ReproBookmark {
            workspace_id: WorkspaceId::new("ws_artifacts")?,
            exp_id: None,
            kind: ReproBookmarkKind::Pin,
            bookmark_key: "best_model".to_owned(),
            note: None,
            payload_json: "{}".to_owned(),
            created_at_ms: 1_700_000_000_000,
            updated_at_ms: 1_700_000_000_000,
        };
        bookmark.validate()?;
        let bookmark_json = serde_json::to_string(&bookmark)?;
        assert!(!bookmark_json.contains("\"exp_id\""));
        assert!(!bookmark_json.contains("\"note\""));
        assert_eq!(
            serde_json::from_str::<ReproBookmark>(&bookmark_json)?,
            bookmark
        );

        bookmark.exp_id = Some(ExperimentId::new("exp_pin_01")?);
        bookmark.note = Some("pin this checkpoint".to_owned());
        bookmark.payload_json = "{\"checkpoint\":\"model.pt\"}".to_owned();
        bookmark.validate()?;
        let populated_json = serde_json::to_string(&bookmark)?;
        assert!(populated_json.contains("\"exp_id\":\"exp_pin_01\""));
        assert!(populated_json.contains("\"note\":\"pin this checkpoint\""));
        assert_eq!(
            serde_json::from_str::<ReproBookmark>(&populated_json)?,
            bookmark
        );

        let mut empty_key = bookmark.clone();
        empty_key.bookmark_key = "   ".to_owned();
        assert_eq!(
            empty_key.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut long_key = bookmark.clone();
        long_key.bookmark_key = "k".repeat(257);
        assert_eq!(
            long_key.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut bad_payload = bookmark.clone();
        bad_payload.payload_json = "{not-json".to_owned();
        assert_eq!(
            bad_payload.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let backward_compatible: ReproBookmark = serde_json::from_str(
            r#"{"workspace_id":"ws_artifacts","kind":"note","bookmark_key":"k","created_at_ms":1,"updated_at_ms":2}"#,
        )?;
        assert_eq!(backward_compatible.payload_json, "{}");
        assert_eq!(backward_compatible.note, None);
        Ok(())
    }
}
