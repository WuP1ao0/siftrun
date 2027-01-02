use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use siftrun_core::{
    ArtifactChangeKind, BriefArtifact, BriefFailure, BriefRun, CoreError, ExperimentBrief,
    ExperimentId, ExperimentStatus, ExperimentStore, MAX_LOG_LIMIT, MetricQuery, MetricRecord,
    ReproBrief, WorkspaceId, shrink_repro_brief_to_budget,
};

use crate::guard_driver::is_guard_failure_reason;

const BRIEF_EXPERIMENT_SCAN_LIMIT: u32 = 64;
const BRIEF_ARTIFACT_SCAN_LIMIT: u32 = 32;
const BRIEF_MAX_BEST_RUNS: usize = 2;
const BRIEF_MAX_ARTIFACTS: usize = 3;
const BRIEF_MAX_OPEN_FAILURES: usize = 3;
const CHECKPOINT_SUFFIXES: &[&str] = &[
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".bin",
    ".h5",
    ".weights",
    ".model",
];
const SCORE_METRIC_TOKENS: &[&str] = &["acc", "f1", "bleu", "map", "psnr", "ssim"];
const GENERIC_LIFECYCLE_REASONS: &[&str] = &[
    "created",
    "started",
    "running",
    "submitted",
    "queued",
    "execution_started",
    "failed",
    "timed_out",
    "orphaned",
];

pub fn build_repro_brief(
    store: &dyn ExperimentStore,
    workspace_id: &WorkspaceId,
) -> Result<ReproBrief, CoreError> {
    let generated_from_schema = store.schema_version()?;
    let mut experiments = store.list_experiments(workspace_id, BRIEF_EXPERIMENT_SCAN_LIMIT)?;
    experiments.sort_by(|left, right| {
        right
            .updated_at_ms
            .cmp(&left.updated_at_ms)
            .then_with(|| right.exp_id.as_str().cmp(left.exp_id.as_str()))
    });
    let best_runs = select_best_runs(store, &experiments)?;
    let latest_artifacts = select_latest_artifacts(store, &experiments)?;
    let open_failures = select_open_failures(store, &experiments)?;
    let mut brief = ReproBrief {
        best_runs,
        latest_artifacts,
        open_failures,
        target_claims: Vec::new(),
        generated_from_schema,
    };
    shrink_repro_brief_to_budget(&mut brief);
    Ok(brief)
}

fn select_best_runs(
    store: &dyn ExperimentStore,
    experiments: &[ExperimentBrief],
) -> Result<Vec<BriefRun>, CoreError> {
    let mut runs = Vec::with_capacity(BRIEF_MAX_BEST_RUNS);
    for experiment in experiments
        .iter()
        .filter(|experiment| experiment.status == ExperimentStatus::Succeeded)
        .take(BRIEF_MAX_BEST_RUNS)
    {
        let metrics = store.query_metrics(&MetricQuery {
            exp_id: experiment.exp_id.clone(),
            names: None,
            limit: MAX_LOG_LIMIT,
        })?;
        let (target_metric, best_value) = select_best_metric(&metrics);
        let git_head = match store.get_run_lineage(&experiment.exp_id) {
            Ok(Some(lineage)) => lineage.git_head.as_deref().and_then(short_git_head),
            Ok(None) | Err(_) => None,
        };
        runs.push(BriefRun {
            exp_id: experiment.exp_id.clone(),
            name: experiment.name.clone(),
            exit_code: experiment.exit_code,
            target_metric,
            best_value,
            git_head,
        });
    }
    Ok(runs)
}

fn select_best_metric(metrics: &[MetricRecord]) -> (Option<String>, Option<f64>) {
    let mut loss_best: Option<(&str, f64)> = None;
    let mut score_best: Option<(&str, f64)> = None;
    let mut latest_finite: Option<(&str, f64, i64, i64)> = None;
    for metric in metrics {
        let Some(value) = metric.value_f64 else {
            continue;
        };
        if metric.special_value.is_some() || !value.is_finite() {
            continue;
        }
        let lower_name = metric.name.to_ascii_lowercase();
        let name = metric.name.as_str();
        if lower_name.contains("loss") {
            let replace = match loss_best {
                None => true,
                Some((best_name, best_value)) => match value.total_cmp(&best_value) {
                    Ordering::Less => true,
                    Ordering::Equal => name < best_name,
                    Ordering::Greater => false,
                },
            };
            if replace {
                loss_best = Some((name, value));
            }
        }
        if SCORE_METRIC_TOKENS
            .iter()
            .any(|token| lower_name.contains(token))
        {
            let replace = match score_best {
                None => true,
                Some((best_name, best_value)) => match value.total_cmp(&best_value) {
                    Ordering::Greater => true,
                    Ordering::Equal => name < best_name,
                    Ordering::Less => false,
                },
            };
            if replace {
                score_best = Some((name, value));
            }
        }
        let step = metric.step.unwrap_or(i64::MIN);
        let replace_latest = match latest_finite {
            None => true,
            Some((best_name, _, best_step, best_recorded_at_ms)) => {
                (step, metric.recorded_at_ms, name) > (best_step, best_recorded_at_ms, best_name)
            }
        };
        if replace_latest {
            latest_finite = Some((name, value, step, metric.recorded_at_ms));
        }
    }
    if let Some((name, value)) = loss_best {
        return (Some(name.to_owned()), Some(value));
    }
    if let Some((name, value)) = score_best {
        return (Some(name.to_owned()), Some(value));
    }
    if let Some((name, value, _, _)) = latest_finite {
        return (Some(name.to_owned()), Some(value));
    }
    (None, None)
}

fn select_latest_artifacts(
    store: &dyn ExperimentStore,
    experiments: &[ExperimentBrief],
) -> Result<Vec<BriefArtifact>, CoreError> {
    let mut scan_order: Vec<&ExperimentBrief> = Vec::with_capacity(experiments.len());
    for experiment in experiments
        .iter()
        .filter(|experiment| experiment.status == ExperimentStatus::Succeeded)
    {
        scan_order.push(experiment);
    }
    for experiment in experiments
        .iter()
        .filter(|experiment| experiment.status != ExperimentStatus::Succeeded)
    {
        scan_order.push(experiment);
    }
    let mut primary: Vec<BriefArtifact> = Vec::with_capacity(BRIEF_MAX_ARTIFACTS);
    let mut deleted: Vec<BriefArtifact> = Vec::with_capacity(BRIEF_MAX_ARTIFACTS);
    let mut present: Vec<BriefArtifact> = Vec::with_capacity(BRIEF_MAX_ARTIFACTS);
    for experiment in scan_order {
        let entries = store.list_run_artifacts(&experiment.exp_id, BRIEF_ARTIFACT_SCAN_LIMIT)?;
        for entry in entries {
            let candidate = BriefArtifact {
                path_rel: entry.path_rel.clone(),
                change_kind: entry.change_kind,
                size_bytes: entry.size_bytes,
                is_checkpoint: is_checkpoint_path(&entry.path_rel),
            };
            let bucket = match entry.change_kind {
                ArtifactChangeKind::Created | ArtifactChangeKind::Modified => &mut primary,
                ArtifactChangeKind::Deleted => &mut deleted,
                ArtifactChangeKind::Present => &mut present,
            };
            if bucket.len() >= BRIEF_MAX_ARTIFACTS {
                continue;
            }
            if bucket
                .iter()
                .any(|existing| existing.path_rel == candidate.path_rel)
            {
                continue;
            }
            bucket.push(candidate);
        }
        if primary.len() >= BRIEF_MAX_ARTIFACTS {
            break;
        }
    }
    let mut selected = Vec::with_capacity(BRIEF_MAX_ARTIFACTS);
    let mut seen_paths: BTreeSet<String> = BTreeSet::new();
    for artifact in primary.into_iter().chain(deleted).chain(present) {
        if selected.len() >= BRIEF_MAX_ARTIFACTS {
            break;
        }
        if !seen_paths.insert(artifact.path_rel.clone()) {
            continue;
        }
        selected.push(artifact);
    }
    Ok(selected)
}

fn select_open_failures(
    store: &dyn ExperimentStore,
    experiments: &[ExperimentBrief],
) -> Result<Vec<BriefFailure>, CoreError> {
    let mut latest_succeeded_ts: BTreeMap<&str, i64> = BTreeMap::new();
    for experiment in experiments
        .iter()
        .filter(|experiment| experiment.status == ExperimentStatus::Succeeded)
    {
        let latest = latest_succeeded_ts
            .entry(experiment.name.as_str())
            .or_insert(experiment.updated_at_ms);
        if experiment.updated_at_ms > *latest {
            *latest = experiment.updated_at_ms;
        }
    }
    let mut failures = Vec::with_capacity(BRIEF_MAX_OPEN_FAILURES);
    for experiment in experiments {
        let is_standard_failure = matches!(
            experiment.status,
            ExperimentStatus::Failed | ExperimentStatus::TimedOut | ExperimentStatus::Orphaned
        );
        let is_cancelled = experiment.status == ExperimentStatus::Cancelled;
        if !is_standard_failure && !is_cancelled {
            continue;
        }
        if latest_succeeded_ts
            .get(experiment.name.as_str())
            .is_some_and(|&succ_ts| succ_ts > experiment.updated_at_ms)
        {
            continue;
        }
        let reason_code = if is_standard_failure {
            failure_reason_code(store, experiment)?
        } else {
            let Some(guard_reason) = guard_failure_reason_for_cancelled(store, &experiment.exp_id)?
            else {
                continue;
            };
            guard_reason
        };
        failures.push(BriefFailure {
            exp_id: experiment.exp_id.clone(),
            name: experiment.name.clone(),
            reason_code,
        });
        if failures.len() >= BRIEF_MAX_OPEN_FAILURES {
            break;
        }
    }
    Ok(failures)
}

fn guard_failure_reason_for_cancelled(
    store: &dyn ExperimentStore,
    exp_id: &ExperimentId,
) -> Result<Option<String>, CoreError> {
    let events = store.list_experiment_events(exp_id)?;
    for event in events.iter().rev() {
        let reason = event.reason.trim();
        if is_guard_failure_reason(reason) {
            return Ok(Some(reason.to_owned()));
        }
    }
    Ok(None)
}

fn failure_reason_code(
    store: &dyn ExperimentStore,
    experiment: &ExperimentBrief,
) -> Result<String, CoreError> {
    let events = store.list_experiment_events(&experiment.exp_id)?;
    for event in events.iter().rev() {
        let reason = event.reason.trim();
        if reason.is_empty() || is_generic_lifecycle_reason(reason) {
            continue;
        }
        return Ok(reason.to_owned());
    }
    if let Some(exit_code) = experiment.exit_code {
        return Ok(format!("exit_code:{exit_code}"));
    }
    let fallback = match experiment.status {
        ExperimentStatus::TimedOut => "timed_out",
        ExperimentStatus::Orphaned => "orphaned",
        _ => "failed",
    };
    Ok(fallback.to_owned())
}

fn is_generic_lifecycle_reason(reason: &str) -> bool {
    let lower = reason.to_ascii_lowercase();
    GENERIC_LIFECYCLE_REASONS.contains(&lower.as_str())
}

pub(crate) fn short_git_head(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.chars().take(12).collect())
    }
}

pub(crate) fn is_checkpoint_path(path_rel: &str) -> bool {
    let lower = path_rel.to_ascii_lowercase();
    if CHECKPOINT_SUFFIXES
        .iter()
        .any(|suffix| lower.ends_with(suffix))
    {
        return true;
    }
    let basename = lower.rsplit(['/', '\\']).next().unwrap_or(lower.as_str());
    basename.contains("checkpoint") || basename.contains("ckpt")
}
