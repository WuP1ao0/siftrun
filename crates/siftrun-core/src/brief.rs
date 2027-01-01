use crate::artifacts::ArtifactChangeKind;
use crate::constants::MAX_REPRO_BRIEF_BYTES;
use crate::envelope::truncate_utf8_bytes;
use crate::ids::ExperimentId;

const MAX_BRIEF_NAME_BYTES: usize = 64;
const MAX_BRIEF_METRIC_BYTES: usize = 64;
const MAX_BRIEF_GIT_HEAD_BYTES: usize = 40;

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BriefRun {
    pub exp_id: ExperimentId,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_metric: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_head: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BriefArtifact {
    pub path_rel: String,
    pub change_kind: ArtifactChangeKind,
    pub size_bytes: u64,
    pub is_checkpoint: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BriefFailure {
    pub exp_id: ExperimentId,
    pub name: String,
    pub reason_code: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BriefClaim {
    pub metric_name: String,
    pub goal: String,
    pub threshold: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReproBrief {
    #[serde(default)]
    pub best_runs: Vec<BriefRun>,
    #[serde(default)]
    pub latest_artifacts: Vec<BriefArtifact>,
    #[serde(default)]
    pub open_failures: Vec<BriefFailure>,
    #[serde(default)]
    pub target_claims: Vec<BriefClaim>,
    pub generated_from_schema: u32,
}

fn brief_fits_budget(brief: &ReproBrief) -> bool {
    serde_json::to_vec(brief).is_ok_and(|bytes| bytes.len() <= MAX_REPRO_BRIEF_BYTES)
}

pub fn shrink_repro_brief_to_budget(brief: &mut ReproBrief) -> bool {
    if brief_fits_budget(brief) {
        return false;
    }
    let mut changed = false;
    while !brief.target_claims.is_empty() {
        brief.target_claims.pop();
        changed = true;
        if brief_fits_budget(brief) {
            return changed;
        }
    }
    while !brief.open_failures.is_empty() {
        brief.open_failures.pop();
        changed = true;
        if brief_fits_budget(brief) {
            return changed;
        }
    }
    while !brief.latest_artifacts.is_empty() {
        brief.latest_artifacts.pop();
        changed = true;
        if brief_fits_budget(brief) {
            return changed;
        }
    }
    while brief.best_runs.len() > 1 {
        brief.best_runs.pop();
        changed = true;
        if brief_fits_budget(brief) {
            return changed;
        }
    }
    let mut truncated_any = false;
    if let Some(run) = brief.best_runs.first_mut() {
        if run.name.len() > MAX_BRIEF_NAME_BYTES {
            run.name = truncate_utf8_bytes(&run.name, MAX_BRIEF_NAME_BYTES);
            truncated_any = true;
        }
        if let Some(metric) = run.target_metric.as_mut()
            && metric.len() > MAX_BRIEF_METRIC_BYTES
        {
            *metric = truncate_utf8_bytes(metric, MAX_BRIEF_METRIC_BYTES);
            truncated_any = true;
        }
        if let Some(git_head) = run.git_head.as_mut()
            && git_head.len() > MAX_BRIEF_GIT_HEAD_BYTES
        {
            *git_head = truncate_utf8_bytes(git_head, MAX_BRIEF_GIT_HEAD_BYTES);
            truncated_any = true;
        }
    }
    if truncated_any {
        changed = true;
        if brief_fits_budget(brief) {
            return changed;
        }
    }
    if !brief_fits_budget(brief) {
        if !brief.best_runs.is_empty() {
            brief.best_runs.clear();
            changed = true;
        }
        if !brief.target_claims.is_empty() {
            brief.target_claims.clear();
            changed = true;
        }
        if !brief.open_failures.is_empty() {
            brief.open_failures.clear();
            changed = true;
        }
        if !brief.latest_artifacts.is_empty() {
            brief.latest_artifacts.clear();
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::{
        BriefArtifact, BriefClaim, BriefFailure, BriefRun, ReproBrief, shrink_repro_brief_to_budget,
    };
    use crate::artifacts::ArtifactChangeKind;
    use crate::constants::MAX_REPRO_BRIEF_BYTES;
    use crate::ids::ExperimentId;

    fn short_best_run(exp_id: &str) -> Result<BriefRun, Box<dyn std::error::Error>> {
        Ok(BriefRun {
            exp_id: ExperimentId::new(exp_id)?,
            name: "short".to_owned(),
            exit_code: Some(0),
            target_metric: None,
            best_value: Some(0.203),
            git_head: None,
        })
    }

    fn short_artifact() -> BriefArtifact {
        BriefArtifact {
            path_rel: "runs/exp/a.txt".to_owned(),
            change_kind: ArtifactChangeKind::Created,
            size_bytes: 1,
            is_checkpoint: false,
        }
    }

    fn short_failure() -> Result<BriefFailure, Box<dyn std::error::Error>> {
        Ok(BriefFailure {
            exp_id: ExperimentId::new("exp_fail_01")?,
            name: "fail".to_owned(),
            reason_code: "exit_code".to_owned(),
        })
    }

    fn brief_json_len(brief: &ReproBrief) -> Result<usize, serde_json::Error> {
        Ok(serde_json::to_vec(brief)?.len())
    }

    #[test]
    fn clean_short_brief_is_untouched() -> Result<(), Box<dyn std::error::Error>> {
        let mut brief = ReproBrief {
            best_runs: vec![short_best_run("exp_brief_01")?],
            latest_artifacts: vec![short_artifact()],
            open_failures: vec![short_failure()?],
            target_claims: vec![BriefClaim {
                metric_name: "loss".to_owned(),
                goal: "min".to_owned(),
                threshold: 0.25,
                status: None,
            }],
            generated_from_schema: 2,
        };
        let original = brief.clone();
        assert!(brief_json_len(&brief)? <= MAX_REPRO_BRIEF_BYTES);
        assert!(!shrink_repro_brief_to_budget(&mut brief));
        assert_eq!(brief, original);

        let json = serde_json::to_string(&brief)?;
        assert!(!json.contains("\"git_head\""));
        assert!(!json.contains("\"target_metric\""));
        assert!(!json.contains("\"status\""));
        let round_trip: ReproBrief = serde_json::from_str(&json)?;
        assert_eq!(round_trip, brief);
        Ok(())
    }

    #[test]
    fn target_claims_drop_first_and_budget_is_met() -> Result<(), Box<dyn std::error::Error>> {
        let best_runs = vec![short_best_run("exp_claims_01")?];
        let artifacts = vec![short_artifact()];
        let failures = vec![short_failure()?];
        let mut claims = Vec::new();
        for idx in 0..10u32 {
            claims.push(BriefClaim {
                metric_name: format!("metric_{idx}_{}", "m".repeat(120)),
                goal: "min".to_owned(),
                threshold: 0.5,
                status: Some("active".to_owned()),
            });
        }
        let mut brief = ReproBrief {
            best_runs: best_runs.clone(),
            latest_artifacts: artifacts.clone(),
            open_failures: failures.clone(),
            target_claims: claims,
            generated_from_schema: 2,
        };
        assert!(brief_json_len(&brief)? > MAX_REPRO_BRIEF_BYTES);
        assert!(shrink_repro_brief_to_budget(&mut brief));
        assert!(brief.target_claims.len() < 10);
        assert!(!brief.target_claims.is_empty());
        assert_eq!(brief.best_runs, best_runs);
        assert_eq!(brief.latest_artifacts, artifacts);
        assert_eq!(brief.open_failures, failures);
        assert!(brief_json_len(&brief)? <= MAX_REPRO_BRIEF_BYTES);
        Ok(())
    }

    #[test]
    fn open_failures_drop_after_claims_and_before_artifacts()
    -> Result<(), Box<dyn std::error::Error>> {
        let best_runs = vec![short_best_run("exp_failures_01")?];
        let artifacts = vec![short_artifact()];
        let mut failures = Vec::new();
        for idx in 0..5u32 {
            failures.push(BriefFailure {
                exp_id: ExperimentId::new(format!("exp_failure_{idx:02}"))?,
                name: "f".repeat(150),
                reason_code: "r".repeat(150),
            });
        }
        let mut brief = ReproBrief {
            best_runs: best_runs.clone(),
            latest_artifacts: artifacts.clone(),
            open_failures: failures,
            target_claims: vec![BriefClaim {
                metric_name: "loss".to_owned(),
                goal: "min".to_owned(),
                threshold: 0.26,
                status: None,
            }],
            generated_from_schema: 2,
        };
        assert!(brief_json_len(&brief)? > MAX_REPRO_BRIEF_BYTES);
        assert!(shrink_repro_brief_to_budget(&mut brief));
        assert!(brief.target_claims.is_empty());
        assert!(brief.open_failures.len() < 5);
        assert!(!brief.open_failures.is_empty());
        assert_eq!(brief.latest_artifacts, artifacts);
        assert_eq!(brief.best_runs, best_runs);
        assert!(brief_json_len(&brief)? <= MAX_REPRO_BRIEF_BYTES);
        Ok(())
    }

    #[test]
    fn latest_artifacts_drop_after_failures_and_before_best_runs()
    -> Result<(), Box<dyn std::error::Error>> {
        let best_runs = vec![short_best_run("exp_artifacts_01")?];
        let mut artifacts = Vec::new();
        for idx in 0..5u32 {
            artifacts.push(BriefArtifact {
                path_rel: format!("runs/exp_{idx:02}/{}", "a".repeat(150)),
                change_kind: ArtifactChangeKind::Modified,
                size_bytes: 4_096,
                is_checkpoint: true,
            });
        }
        let mut brief = ReproBrief {
            best_runs: best_runs.clone(),
            latest_artifacts: artifacts,
            open_failures: Vec::new(),
            target_claims: Vec::new(),
            generated_from_schema: 2,
        };
        assert!(brief_json_len(&brief)? > MAX_REPRO_BRIEF_BYTES);
        assert!(shrink_repro_brief_to_budget(&mut brief));
        assert!(brief.latest_artifacts.len() < 5);
        assert!(!brief.latest_artifacts.is_empty());
        assert_eq!(brief.best_runs, best_runs);
        assert!(brief.open_failures.is_empty());
        assert!(brief.target_claims.is_empty());
        assert!(brief_json_len(&brief)? <= MAX_REPRO_BRIEF_BYTES);
        Ok(())
    }

    #[test]
    fn best_runs_pop_to_one_then_truncate_and_clear_when_needed()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut best_runs = Vec::new();
        for idx in 0..4u32 {
            best_runs.push(BriefRun {
                exp_id: ExperimentId::new(format!("exp_runs_{idx:02}"))?,
                name: "n".repeat(300),
                exit_code: Some(0),
                target_metric: Some("loss".to_owned()),
                best_value: Some(0.2),
                git_head: None,
            });
        }
        let mut brief = ReproBrief {
            best_runs,
            latest_artifacts: Vec::new(),
            open_failures: Vec::new(),
            target_claims: Vec::new(),
            generated_from_schema: 2,
        };
        assert!(brief_json_len(&brief)? > MAX_REPRO_BRIEF_BYTES);
        assert!(shrink_repro_brief_to_budget(&mut brief));
        assert_eq!(brief.best_runs.len(), 1);
        assert!(brief_json_len(&brief)? <= MAX_REPRO_BRIEF_BYTES);

        let mut single = ReproBrief {
            best_runs: vec![BriefRun {
                exp_id: ExperimentId::new("exp_truncate_01")?,
                name: "n".repeat(10_000),
                exit_code: Some(0),
                target_metric: Some("m".repeat(10_000)),
                best_value: Some(0.1),
                git_head: Some("g".repeat(10_000)),
            }],
            latest_artifacts: Vec::new(),
            open_failures: Vec::new(),
            target_claims: Vec::new(),
            generated_from_schema: 2,
        };
        assert!(brief_json_len(&single)? > MAX_REPRO_BRIEF_BYTES);
        assert!(shrink_repro_brief_to_budget(&mut single));
        assert_eq!(single.best_runs.len(), 1);
        assert_eq!(single.best_runs[0].name.len(), 64);
        assert!(brief_json_len(&single)? <= MAX_REPRO_BRIEF_BYTES);

        let mut pathological = ReproBrief {
            best_runs: vec![BriefRun {
                exp_id: ExperimentId::new("e".repeat(128))?,
                name: "\u{0001}".repeat(10_000),
                exit_code: Some(0),
                target_metric: Some("\u{0002}".repeat(10_000)),
                best_value: Some(0.1),
                git_head: Some("\u{0003}".repeat(10_000)),
            }],
            latest_artifacts: Vec::new(),
            open_failures: Vec::new(),
            target_claims: Vec::new(),
            generated_from_schema: 2,
        };
        assert!(brief_json_len(&pathological)? > MAX_REPRO_BRIEF_BYTES);
        assert!(shrink_repro_brief_to_budget(&mut pathological));
        assert!(pathological.best_runs.is_empty());
        assert!(brief_json_len(&pathological)? <= MAX_REPRO_BRIEF_BYTES);
        Ok(())
    }

    #[test]
    fn adversarial_multibyte_strings_shrink_safely_within_budget()
    -> Result<(), Box<dyn std::error::Error>> {
        let cjk = "\u{6c49}".repeat(3_500);
        let rocket = "\u{1f680}".repeat(2_500);
        let mut brief = ReproBrief {
            best_runs: vec![
                BriefRun {
                    exp_id: ExperimentId::new("exp_cjk_01")?,
                    name: format!("{cjk}{rocket}"),
                    exit_code: Some(0),
                    target_metric: Some(format!("{cjk}{rocket}")),
                    best_value: Some(0.2),
                    git_head: Some(format!("{cjk}{rocket}")),
                },
                BriefRun {
                    exp_id: ExperimentId::new("exp_cjk_02")?,
                    name: rocket.clone(),
                    exit_code: Some(0),
                    target_metric: Some(cjk.clone()),
                    best_value: Some(0.3),
                    git_head: None,
                },
            ],
            latest_artifacts: vec![BriefArtifact {
                path_rel: format!("{cjk}/{rocket}.pt"),
                change_kind: ArtifactChangeKind::Created,
                size_bytes: 9_999,
                is_checkpoint: true,
            }],
            open_failures: vec![BriefFailure {
                exp_id: ExperimentId::new("exp_cjk_fail")?,
                name: format!("{rocket}{cjk}"),
                reason_code: format!("{cjk}{rocket}"),
            }],
            target_claims: vec![BriefClaim {
                metric_name: format!("{cjk}{rocket}"),
                goal: "min".to_owned(),
                threshold: 0.1,
                status: Some(format!("{rocket}{cjk}")),
            }],
            generated_from_schema: 2,
        };
        assert!(brief_json_len(&brief)? > MAX_REPRO_BRIEF_BYTES);
        assert!(shrink_repro_brief_to_budget(&mut brief));
        let bytes = serde_json::to_vec(&brief)?;
        assert!(bytes.len() <= MAX_REPRO_BRIEF_BYTES);
        let decoded = std::str::from_utf8(&bytes)?;
        assert!(!decoded.is_empty());
        let round_trip: ReproBrief = serde_json::from_slice(&bytes)?;
        assert_eq!(round_trip, brief);
        assert!(brief.best_runs.len() <= 1);
        Ok(())
    }
}
