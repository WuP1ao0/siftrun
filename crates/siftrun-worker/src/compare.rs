use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use siftrun_core::{
    ArtifactChangeKind, ArtifactRef, CompareArtifactSummary, CompareData, CompareRow,
    CompareRunValue, CoreError, ExperimentId, ExperimentRecord, ExperimentStore, ExternalRunReader,
    ExternalRunSummary, HyperparamDiff, LineageView, LogAndMetricsData, LogAndMetricsInput,
    MAX_COMPARE_EXPERIMENTS, MAX_ENVELOPE_BYTES, MetricQuery, MetricRecord, RequestId,
    ResponseEnvelope, WorkspaceId, extract_hyperparams, sha256_hex, validate_relative_path,
};

use crate::brief::{is_checkpoint_path, short_git_head};

const COMPARE_METRIC_SCAN_LIMIT: u32 = 4_096;
const COMPARE_ARTIFACT_SCAN_LIMIT: u32 = 128;
const COMPARE_ARTIFACT_TOP_PATHS: usize = 3;
const COMPARE_HASH_PREFIX_LEN: usize = 16;

const HIGHER_IS_BETTER_TOKENS: &[&str] = &[
    "acc",
    "f1",
    "bleu",
    "map",
    "psnr",
    "ssim",
    "auc",
    "rouge",
    "recall",
    "precision",
    "score",
    "reward",
];

const LOWER_IS_BETTER_TOKENS: &[&str] = &[
    "loss",
    "err",
    "ppl",
    "perplexity",
    "mse",
    "mae",
    "rmse",
    "wer",
    "cer",
    "nll",
    "bpd",
    "latency",
];

pub struct CompareExecutionContext<'a> {
    pub store: &'a dyn ExperimentStore,
    pub workspace_id: &'a WorkspaceId,
    pub workspace_root: &'a Path,
    pub external_run_reader: Option<&'a dyn ExternalRunReader>,
}

#[derive(Default)]
struct RunMetricStats {
    unit: Option<String>,
    final_value: Option<f64>,
    min_value: Option<f64>,
    max_value: Option<f64>,
    count: u64,
    special_value_count: u64,
}

impl RunMetricStats {
    fn fold(&mut self, record: &MetricRecord) {
        if let Some(unit) = record
            .unit
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty() && !u.chars().any(char::is_control))
        {
            self.unit = Some(unit.to_owned());
        }
        if record.special_value.is_some() || record.value_f64.is_some_and(|v| !v.is_finite()) {
            self.special_value_count = self.special_value_count.saturating_add(1);
            return;
        }
        let Some(value) = record.value_f64 else {
            return;
        };
        self.count = self.count.saturating_add(1);
        self.min_value = Some(match self.min_value {
            Some(current) => current.min(value),
            None => value,
        });
        self.max_value = Some(match self.max_value {
            Some(current) => current.max(value),
            None => value,
        });
        self.final_value = Some(value);
    }
}

pub(crate) fn resolve_compare_exp_ids(
    baseline: &ExperimentId,
    extras: Option<&[ExperimentId]>,
) -> Result<Vec<ExperimentId>, CoreError> {
    let mut ordered = Vec::with_capacity(MAX_COMPARE_EXPERIMENTS);
    let mut seen = HashSet::new();
    seen.insert(baseline.clone());
    ordered.push(baseline.clone());
    if let Some(extra_ids) = extras {
        for exp_id in extra_ids {
            if seen.insert(exp_id.clone()) {
                ordered.push(exp_id.clone());
            }
        }
    }
    if ordered.len() < 2 {
        return Err(CoreError::InvalidInput(
            "compare mode requires at least 2 distinct experiment IDs".to_owned(),
        ));
    }
    if ordered.len() > MAX_COMPARE_EXPERIMENTS {
        return Err(CoreError::InvalidInput(format!(
            "compare mode supports at most {MAX_COMPARE_EXPERIMENTS} distinct experiment IDs, got {}",
            ordered.len()
        )));
    }
    Ok(ordered)
}

fn select_best_value(metric_name: &str, stats: &RunMetricStats) -> Option<f64> {
    let lower = metric_name.to_ascii_lowercase();
    if LOWER_IS_BETTER_TOKENS
        .iter()
        .any(|token| lower.contains(token))
    {
        return stats.min_value;
    }
    if HIGHER_IS_BETTER_TOKENS
        .iter()
        .any(|token| lower.contains(token))
    {
        return stats.max_value;
    }
    stats.final_value
}

fn normalize_zero(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

pub(crate) fn compute_deltas(
    baseline: Option<f64>,
    candidate: Option<f64>,
) -> (Option<f64>, Option<f64>) {
    let (Some(base), Some(cand)) = (baseline, candidate) else {
        return (None, None);
    };
    if !base.is_finite() || !cand.is_finite() {
        return (None, None);
    }
    let diff = cand - base;
    if !diff.is_finite() {
        return (None, None);
    }
    let delta_abs = Some(normalize_zero(diff));
    let denom = base.abs();
    if denom == 0.0 || !denom.is_finite() {
        return (delta_abs, None);
    }
    let pct = (diff / denom) * 100.0;
    let delta_pct = if pct.is_finite() {
        Some(normalize_zero(pct))
    } else {
        None
    };
    (delta_abs, delta_pct)
}

fn change_kind_rank(kind: ArtifactChangeKind) -> u8 {
    match kind {
        ArtifactChangeKind::Created => 0,
        ArtifactChangeKind::Modified => 1,
        ArtifactChangeKind::Deleted => 2,
        ArtifactChangeKind::Present => 3,
    }
}

fn build_artifact_summary(
    store: &dyn ExperimentStore,
    exp_ids: &[ExperimentId],
) -> Vec<CompareArtifactSummary> {
    let mut summaries = Vec::new();
    for exp_id in exp_ids {
        let Ok(mut entries) = store.list_run_artifacts(exp_id, COMPARE_ARTIFACT_SCAN_LIMIT) else {
            continue;
        };
        if entries.is_empty() {
            continue;
        }
        let total_count = entries.len();
        let total_bytes = entries
            .iter()
            .fold(0u64, |acc, entry| acc.saturating_add(entry.size_bytes));
        entries.sort_by(|left, right| {
            let left_ckpt = is_checkpoint_path(&left.path_rel);
            let right_ckpt = is_checkpoint_path(&right.path_rel);
            right_ckpt
                .cmp(&left_ckpt)
                .then_with(|| {
                    change_kind_rank(left.change_kind).cmp(&change_kind_rank(right.change_kind))
                })
                .then_with(|| left.path_rel.cmp(&right.path_rel))
        });
        let mut seen_paths = HashSet::new();
        let mut top_paths = Vec::with_capacity(COMPARE_ARTIFACT_TOP_PATHS);
        for entry in entries {
            let trimmed = entry.path_rel.trim();
            if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
                continue;
            }
            if seen_paths.insert(trimmed.to_owned()) {
                top_paths.push(trimmed.to_owned());
                if top_paths.len() >= COMPARE_ARTIFACT_TOP_PATHS {
                    break;
                }
            }
        }
        summaries.push(CompareArtifactSummary {
            exp_id: exp_id.clone(),
            total_count,
            total_bytes,
            top_paths,
        });
    }
    summaries
}

fn unavailable_external_run(path: String, note: impl Into<String>) -> ExternalRunSummary {
    let cleaned_note: String = note.into().chars().filter(|ch| !ch.is_control()).collect();
    ExternalRunSummary {
        path,
        format: "unknown".to_owned(),
        status: "unavailable".to_owned(),
        metrics: Vec::new(),
        hyperparams: BTreeMap::new(),
        skipped_records: 0,
        degraded_note: if cleaned_note.trim().is_empty() {
            None
        } else {
            Some(cleaned_note)
        },
    }
}

#[cfg(windows)]
fn is_symlink_or_reparse(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt as _;

    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    meta.file_type().is_symlink() || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
}

#[cfg(not(windows))]
fn is_symlink_or_reparse(meta: &std::fs::Metadata) -> bool {
    meta.file_type().is_symlink()
}

fn resolve_safe_workspace_path(
    workspace_root: &Path,
    normalized_rel: &str,
) -> Result<Option<PathBuf>, CoreError> {
    let Ok(canon_root) = workspace_root.canonicalize() else {
        return Ok(None);
    };
    let mut current = workspace_root.to_path_buf();
    if normalized_rel != "." {
        for segment in normalized_rel.split('/') {
            if segment.is_empty() || segment == "." {
                continue;
            }
            current.push(segment);
            let meta = match std::fs::symlink_metadata(&current) {
                Ok(meta) => meta,
                Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
                Err(_) => return Ok(None),
            };
            if is_symlink_or_reparse(&meta) {
                match current.canonicalize() {
                    Ok(canon_step) if canon_step.starts_with(&canon_root) => {
                        return Err(CoreError::PathTraversalDenied(format!(
                            "symlink external run path is not permitted: {normalized_rel}"
                        )));
                    }
                    _ => {
                        return Err(CoreError::PathTraversalDenied(format!(
                            "external run symlink escapes workspace root: {normalized_rel}"
                        )));
                    }
                }
            }
        }
    }
    let canon_target = match current.canonicalize() {
        Ok(path) => path,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(_) => return Ok(None),
    };
    if !canon_target.starts_with(&canon_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "external run path escapes workspace root: {normalized_rel}"
        )));
    }
    Ok(Some(current))
}

fn collect_external_runs(
    workspace_root: &Path,
    reader: Option<&dyn ExternalRunReader>,
    raw_paths: Option<&[String]>,
) -> Result<Vec<ExternalRunSummary>, CoreError> {
    let Some(paths) = raw_paths else {
        return Ok(Vec::new());
    };
    let mut summaries = Vec::with_capacity(paths.len());
    for raw_path in paths {
        let normalized = validate_relative_path(raw_path)?;
        let Some(safe_path) = resolve_safe_workspace_path(workspace_root, &normalized)? else {
            summaries.push(unavailable_external_run(
                normalized,
                "external run path not found",
            ));
            continue;
        };
        let Some(ext_reader) = reader else {
            summaries.push(unavailable_external_run(
                normalized,
                "external run reader not configured",
            ));
            continue;
        };
        let mut summary = ext_reader.read_external_run(&safe_path);
        summary.path = normalized.clone();
        if summary.validate().is_err() {
            summary = unavailable_external_run(
                normalized,
                "external run summary failed schema validation",
            );
        }
        summaries.push(summary);
    }
    Ok(summaries)
}

pub fn build_compare_data(
    ctx: &CompareExecutionContext<'_>,
    input: &LogAndMetricsInput,
    row_limit: Option<usize>,
) -> Result<(CompareData, usize), CoreError> {
    input.validate()?;
    let exp_ids = resolve_compare_exp_ids(&input.exp_id, input.compare_exp_ids.as_deref())?;

    let mut records: Vec<ExperimentRecord> = Vec::with_capacity(exp_ids.len());
    for exp_id in &exp_ids {
        let Some(record) = ctx.store.get_experiment(exp_id)? else {
            return Err(CoreError::NotFound(format!(
                "experiment not found: {exp_id}"
            )));
        };
        if &record.workspace_id != ctx.workspace_id {
            return Err(CoreError::NotFound(format!(
                "experiment not found in workspace: {exp_id}"
            )));
        }
        records.push(record);
    }

    let mut per_run_metrics: Vec<HashMap<String, RunMetricStats>> =
        Vec::with_capacity(exp_ids.len());
    let mut baseline_order: Vec<String> = Vec::new();
    let mut baseline_seen: HashSet<String> = HashSet::new();
    let mut non_baseline_names: BTreeSet<String> = BTreeSet::new();

    for (idx, exp_id) in exp_ids.iter().enumerate() {
        let metric_records = ctx.store.query_metrics(&MetricQuery {
            exp_id: exp_id.clone(),
            names: input.metric_names.clone(),
            limit: COMPARE_METRIC_SCAN_LIMIT,
        })?;
        let mut map: HashMap<String, RunMetricStats> = HashMap::new();
        for metric in &metric_records {
            let trimmed_name = metric.name.trim();
            if trimmed_name.is_empty() || trimmed_name.chars().any(char::is_control) {
                continue;
            }
            if idx == 0 {
                if baseline_seen.insert(trimmed_name.to_owned()) {
                    baseline_order.push(trimmed_name.to_owned());
                }
            } else if !baseline_seen.contains(trimmed_name) {
                non_baseline_names.insert(trimmed_name.to_owned());
            }
            map.entry(trimmed_name.to_owned()).or_default().fold(metric);
        }
        per_run_metrics.push(map);
    }

    let mut ordered_metric_names = baseline_order;
    for name in non_baseline_names {
        if !baseline_seen.contains(&name) {
            ordered_metric_names.push(name);
        }
    }
    if let Some(limit) = row_limit {
        ordered_metric_names.truncate(limit);
    }

    let mut rows = Vec::with_capacity(ordered_metric_names.len());
    let mut total_anomalies = 0usize;

    for metric_name in ordered_metric_names {
        let baseline_value = per_run_metrics
            .first()
            .and_then(|map| map.get(&metric_name))
            .and_then(|stats| stats.final_value)
            .filter(|val| val.is_finite());
        let unit = per_run_metrics
            .iter()
            .find_map(|map| map.get(&metric_name).and_then(|stats| stats.unit.clone()));
        let mut values = Vec::with_capacity(exp_ids.len());
        for (idx, exp_id) in exp_ids.iter().enumerate() {
            if let Some(stats) = per_run_metrics[idx].get(&metric_name) {
                let best_value = select_best_value(&metric_name, stats);
                let (delta_abs, delta_pct) = compute_deltas(baseline_value, stats.final_value);
                total_anomalies = total_anomalies.saturating_add(
                    usize::try_from(stats.special_value_count).unwrap_or(usize::MAX),
                );
                values.push(CompareRunValue {
                    exp_id: exp_id.clone(),
                    final_value: stats.final_value,
                    min_value: stats.min_value,
                    max_value: stats.max_value,
                    best_value,
                    delta_abs,
                    delta_pct,
                    count: stats.count,
                    special_value_count: stats.special_value_count,
                });
            } else {
                values.push(CompareRunValue {
                    exp_id: exp_id.clone(),
                    final_value: None,
                    min_value: None,
                    max_value: None,
                    best_value: None,
                    delta_abs: None,
                    delta_pct: None,
                    count: 0,
                    special_value_count: 0,
                });
            }
        }
        rows.push(CompareRow {
            metric_name,
            unit,
            baseline_value,
            values,
        });
    }

    let mut lineage = Vec::new();
    let mut run_hyperparams: Vec<(&ExperimentId, BTreeMap<String, String>)> =
        Vec::with_capacity(exp_ids.len());
    let mut all_hp_keys: BTreeSet<String> = BTreeSet::new();

    for (exp_id, record) in exp_ids.iter().zip(records.iter()) {
        let hp = match ctx.store.get_run_lineage(exp_id) {
            Ok(Some(lin)) => {
                let params = lin.hyperparams.clone();
                let mut view = LineageView::from(lin);
                view.git_head = view.git_head.as_deref().and_then(short_git_head);
                lineage.push(view);
                params
            }
            Ok(None) | Err(_) => extract_hyperparams(&record.command),
        };
        for key in hp.keys() {
            all_hp_keys.insert(key.clone());
        }
        run_hyperparams.push((exp_id, hp));
    }

    let mut hyperparam_diff = Vec::new();
    for key in all_hp_keys {
        let mut values = BTreeMap::new();
        for (exp_id, hp) in &run_hyperparams {
            values.insert((*exp_id).clone(), hp.get(&key).cloned());
        }
        let mut iter = values.values();
        let first = iter.next();
        let all_equal = iter.all(|candidate| Some(candidate) == first);
        if !all_equal {
            hyperparam_diff.push(HyperparamDiff { key, values });
        }
    }

    let artifact_summary = build_artifact_summary(ctx.store, &exp_ids);
    let external_runs = collect_external_runs(
        ctx.workspace_root,
        ctx.external_run_reader,
        input.external_runs.as_deref(),
    )?;

    let compare = CompareData {
        baseline_exp_id: exp_ids[0].clone(),
        compared_exp_ids: exp_ids,
        rows,
        hyperparam_diff,
        lineage,
        artifact_summary,
        external_runs,
        artifact_ref: None,
    };
    compare.validate()?;
    Ok((compare, total_anomalies))
}

fn ensure_contained_subdir(
    parent: &Path,
    child_name: &str,
    canon_root: &Path,
) -> Result<PathBuf, CoreError> {
    let dir = parent.join(child_name);
    match std::fs::symlink_metadata(&dir) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) || !meta.file_type().is_dir() {
                return Err(CoreError::PathTraversalDenied(format!(
                    "compare directory component is not a safe directory: {child_name}"
                )));
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => match std::fs::create_dir(&dir) {
            Ok(()) => {}
            Err(create_err) if create_err.kind() == ErrorKind::AlreadyExists => {
                let meta = std::fs::symlink_metadata(&dir).map_err(|meta_err| {
                    CoreError::StorageFailure(format!(
                        "failed to inspect compare directory: {meta_err}"
                    ))
                })?;
                if is_symlink_or_reparse(&meta) || !meta.file_type().is_dir() {
                    return Err(CoreError::PathTraversalDenied(format!(
                        "compare directory component is not a safe directory: {child_name}"
                    )));
                }
            }
            Err(create_err) => {
                return Err(CoreError::StorageFailure(format!(
                    "failed to create compare directory: {create_err}"
                )));
            }
        },
        Err(err) => {
            return Err(CoreError::StorageFailure(format!(
                "failed to inspect compare directory: {err}"
            )));
        }
    }
    let canon_dir = dir.canonicalize().map_err(|err| {
        CoreError::StorageFailure(format!("failed to canonicalize compare directory: {err}"))
    })?;
    if !canon_dir.starts_with(canon_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "compare directory escapes workspace root: {child_name}"
        )));
    }
    Ok(dir)
}

fn verify_safe_artifact_target(abs_path: &Path, canon_parent: &Path) -> Result<bool, CoreError> {
    match std::fs::symlink_metadata(abs_path) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) || !meta.file_type().is_file() {
                return Err(CoreError::PathTraversalDenied(
                    "compare artifact target is a symlink or non-regular file".to_owned(),
                ));
            }
            let canon_target = abs_path.canonicalize().map_err(|err| {
                CoreError::StorageFailure(format!(
                    "failed to canonicalize compare artifact target: {err}"
                ))
            })?;
            if !canon_target.starts_with(canon_parent) {
                return Err(CoreError::PathTraversalDenied(
                    "compare artifact target escapes compare directory".to_owned(),
                ));
            }
            Ok(true)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(CoreError::StorageFailure(format!(
            "failed to inspect compare artifact target: {err}"
        ))),
    }
}

fn persist_compare_artifact(
    workspace_root: &Path,
    compare: &CompareData,
) -> Result<ArtifactRef, CoreError> {
    let payload = serde_json::to_vec(compare).map_err(|err| {
        CoreError::InternalError(format!("failed to serialize compare artifact: {err}"))
    })?;
    let digest = sha256_hex(&payload);
    let prefix = &digest[..COMPARE_HASH_PREFIX_LEN];
    let rel_path = format!(".siftrun/compare/{prefix}.json");
    let artifact_ref = ArtifactRef::new(&rel_path)?;

    let canon_root = workspace_root.canonicalize().map_err(|err| {
        CoreError::StorageFailure(format!("failed to canonicalize workspace root: {err}"))
    })?;
    let siftrun_dir = ensure_contained_subdir(workspace_root, ".siftrun", &canon_root)?;
    let compare_dir = ensure_contained_subdir(&siftrun_dir, "compare", &canon_root)?;
    let canon_parent = compare_dir.canonicalize().map_err(|err| {
        CoreError::StorageFailure(format!(
            "failed to canonicalize compare artifact directory: {err}"
        ))
    })?;
    if !canon_parent.starts_with(&canon_root) {
        return Err(CoreError::PathTraversalDenied(
            "compare artifact directory escapes workspace root".to_owned(),
        ));
    }

    let abs_path = canon_parent.join(format!("{prefix}.json"));
    let _ = verify_safe_artifact_target(&abs_path, &canon_parent)?;

    let pid = std::process::id();
    let mut last_err: Option<std::io::Error> = None;
    for attempt in 0..32u64 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let tmp_path = canon_parent.join(format!(".{prefix}.{pid}.{nanos}.{attempt}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(mut file) => {
                if let Err(err) = file.write_all(&payload) {
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(CoreError::StorageFailure(format!(
                        "failed to write compare artifact temp file: {err}"
                    )));
                }
                let _ = file.sync_all();
                drop(file);
                if let Err(err) = verify_safe_artifact_target(&abs_path, &canon_parent) {
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(err);
                }
                if let Err(err) = std::fs::rename(&tmp_path, &abs_path) {
                    let _ = std::fs::remove_file(&tmp_path);
                    match verify_safe_artifact_target(&abs_path, &canon_parent) {
                        Ok(true) => return Ok(artifact_ref),
                        Err(target_err) => return Err(target_err),
                        Ok(false) => {
                            return Err(CoreError::StorageFailure(format!(
                                "failed to rename compare artifact temp file: {err}"
                            )));
                        }
                    }
                }
                return Ok(artifact_ref);
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                last_err = Some(err);
                continue;
            }
            Err(err) => {
                return Err(CoreError::StorageFailure(format!(
                    "failed to create compare artifact temp file: {err}"
                )));
            }
        }
    }
    let reason = last_err.map_or_else(|| "unknown".to_owned(), |err| err.to_string());
    Err(CoreError::StorageFailure(format!(
        "failed to allocate compare artifact temp file: {reason}"
    )))
}

pub(crate) fn maybe_persist_compare_overflow(
    workspace_root: &Path,
    tool_name: &str,
    request_id: &RequestId,
    data: &mut LogAndMetricsData,
) {
    let probe = ResponseEnvelope::ok(tool_name, request_id.clone(), &*data);
    let fits_budget = serde_json::to_vec(&probe)
        .map(|bytes| bytes.len().cmp(&MAX_ENVELOPE_BYTES) != Ordering::Greater)
        .unwrap_or(false);
    if fits_budget {
        return;
    }
    let Some(compare) = data.compare.as_ref() else {
        return;
    };
    if let Ok(artifact_ref) = persist_compare_artifact(workspace_root, compare) {
        data.artifact_ref = Some(artifact_ref.clone());
        if let Some(cmp) = data.compare.as_mut() {
            cmp.artifact_ref = Some(artifact_ref);
        }
    }
}
