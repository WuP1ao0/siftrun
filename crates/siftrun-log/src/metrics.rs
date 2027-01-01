use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use serde_json::Value;
use siftrun_core::{ExtractedMetric, MetricSpecialValue};

use crate::diagnostic::{
    contains_ascii_ci, find_ascii_ci, is_curl_error_bytes, starts_with_ascii_ci,
};

const LOSS_EXPLOSION_THRESHOLD: f64 = 1e6;

#[derive(Debug, Clone, Copy, PartialEq)]
enum ParsedValue {
    Finite {
        value: f64,
        unit: Option<&'static str>,
    },
    Special(MetricSpecialValue),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MetricDedupKey {
    name: String,
    step: Option<i64>,
    epoch: Option<i64>,
    value_bits: Option<u64>,
    special_value: Option<MetricSpecialValue>,
    unit: Option<String>,
    is_anomaly: bool,
}

impl MetricDedupKey {
    fn from_metric(metric: &ExtractedMetric) -> Self {
        Self {
            name: metric.name.clone(),
            step: metric.step,
            epoch: metric.epoch,
            value_bits: metric.value_f64.map(f64::to_bits),
            special_value: metric.special_value,
            unit: metric.unit.clone(),
            is_anomaly: metric.is_anomaly,
        }
    }

    fn matches_uncoord(&self, metric: &ExtractedMetric) -> bool {
        self.value_bits == metric.value_f64.map(f64::to_bits)
            && self.special_value == metric.special_value
            && self.unit.as_deref() == metric.unit.as_deref()
            && self.is_anomaly == metric.is_anomaly
    }

    fn update_uncoord(&mut self, metric: &ExtractedMetric) {
        self.value_bits = metric.value_f64.map(f64::to_bits);
        self.special_value = metric.special_value;
        if self.unit.as_deref() != metric.unit.as_deref() {
            self.unit.clone_from(&metric.unit);
        }
        self.is_anomaly = metric.is_anomaly;
    }
}

#[derive(Clone, Copy)]
struct LineFeatures {
    has_table_bar: bool,
    pipe_count: u8,
    has_box_drawing: bool,
    has_lbrace: bool,
    has_rbrace: bool,
    has_lbracket: bool,
    has_comma: bool,
    has_eq_or_colon: bool,
    has_percent: bool,
    has_lparen: bool,
    has_plus: bool,
    has_tab: bool,
}

fn scan_line_features(bytes: &[u8]) -> LineFeatures {
    let mut bar_count = 0u8;
    let mut pipe_count = 0u8;
    let mut has_unicode_bar = false;
    let mut has_box_drawing = false;
    let mut has_lbrace = false;
    let mut has_rbrace = false;
    let mut has_lbracket = false;
    let mut has_comma = false;
    let mut has_eq_or_colon = false;
    let mut has_percent = false;
    let mut has_lparen = false;
    let mut has_plus = false;
    let mut has_tab = false;

    let mut i = 0;
    let n = bytes.len();
    while i < n {
        match bytes[i] {
            b'|' => {
                if bar_count < 2 {
                    bar_count += 1;
                }
                if pipe_count < 2 {
                    pipe_count += 1;
                }
            }
            0xE2 if i + 2 < n && matches!(bytes[i + 1], 0x94 | 0x95) => {
                has_box_drawing = true;
                let b1 = bytes[i + 1];
                let b2 = bytes[i + 2];
                if (b1 == 0x94 && matches!(b2, 0x82 | 0x83)) || (b1 == 0x95 && b2 == 0x91) {
                    has_unicode_bar = true;
                    if bar_count < 2 {
                        bar_count += 1;
                    }
                }
                i += 3;
                continue;
            }
            b'{' => has_lbrace = true,
            b'}' => has_rbrace = true,
            b'[' => has_lbracket = true,
            b',' => has_comma = true,
            b'=' | b':' => has_eq_or_colon = true,
            b'%' => has_percent = true,
            b'(' => has_lparen = true,
            b'+' => has_plus = true,
            b'\t' => has_tab = true,
            _ => {}
        }
        i += 1;
    }

    LineFeatures {
        has_table_bar: bar_count >= 2 || has_unicode_bar,
        pipe_count,
        has_box_drawing,
        has_lbrace,
        has_rbrace,
        has_lbracket,
        has_comma,
        has_eq_or_colon,
        has_percent,
        has_lparen,
        has_plus,
        has_tab,
    }
}

pub fn extract_metrics(lines: &[String]) -> Vec<ExtractedMetric> {
    extract_metrics_from_slices(lines)
}

pub(crate) fn extract_metrics_from_slices<S: AsRef<str>>(lines: &[S]) -> Vec<ExtractedMetric> {
    let mut results = Vec::new();
    let mut seen_coord_metrics: HashSet<MetricDedupKey> = HashSet::new();
    let mut last_uncoord_by_name: HashMap<String, MetricDedupKey> = HashMap::new();
    let mut active_table: Option<ActiveTableState> = None;
    let mut active_csv_headers: Option<Vec<TableHeaderCol>> = None;
    let mut yolo_table = YoloEvalTableState::default();
    let mut banner_epoch: Option<i64> = None;
    let mut prev_fast_skip_line: Option<&str> = None;
    let mut in_wandb_summary = false;
    let mut in_sklearn_report = false;

    for (line_idx, raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.as_ref().trim();
        if trimmed.is_empty() {
            active_table = None;
            active_csv_headers = None;
            yolo_table.reset();
            in_wandb_summary = false;
            prev_fast_skip_line = None;
            continue;
        }

        if active_table.is_none()
            && active_csv_headers.is_none()
            && !yolo_table.is_active()
            && !in_wandb_summary
            && !in_sklearn_report
            && prev_fast_skip_line == Some(trimmed)
        {
            continue;
        }

        if let Some(wandb_body) = strip_wandb_prefix(trimmed) {
            active_table = None;
            active_csv_headers = None;
            yolo_table.reset();
            in_sklearn_report = false;
            if starts_with_ascii_ci(wandb_body.as_bytes(), b"run summary:") {
                in_wandb_summary = true;
                prev_fast_skip_line = None;
                continue;
            }
            if in_wandb_summary {
                if is_wandb_summary_terminator(wandb_body) {
                    in_wandb_summary = false;
                    prev_fast_skip_line = None;
                    continue;
                }
                if let Some(metric) = parse_wandb_summary_metric(wandb_body, banner_epoch) {
                    push_deduped(
                        metric,
                        &mut results,
                        &mut seen_coord_metrics,
                        &mut last_uncoord_by_name,
                    );
                }
                prev_fast_skip_line = None;
                continue;
            }
            prev_fast_skip_line = Some(trimmed);
            continue;
        }

        in_wandb_summary = false;

        if is_sklearn_report_header(trimmed) {
            active_table = None;
            active_csv_headers = None;
            yolo_table.reset();
            in_sklearn_report = true;
            prev_fast_skip_line = None;
            continue;
        }

        if in_sklearn_report {
            match parse_sklearn_report_line(trimmed, banner_epoch) {
                SklearnReportLine::Aggregate(metrics) => {
                    active_csv_headers = None;
                    for metric in metrics {
                        push_deduped(
                            metric,
                            &mut results,
                            &mut seen_coord_metrics,
                            &mut last_uncoord_by_name,
                        );
                    }
                    prev_fast_skip_line = None;
                    continue;
                }
                SklearnReportLine::ClassRow => {
                    active_csv_headers = None;
                    prev_fast_skip_line = None;
                    continue;
                }
                SklearnReportLine::NotReport => {
                    in_sklearn_report = false;
                }
            }
        }

        if let Some(yolo_cols) = try_parse_yolo_eval_header(trimmed) {
            active_table = None;
            active_csv_headers = None;
            yolo_table.set_cols(yolo_cols);
            prev_fast_skip_line = None;
            continue;
        }

        if let Some(yolo_cols) = yolo_table.cols() {
            if let Some(yolo_metrics) = parse_yolo_eval_row(trimmed, yolo_cols, banner_epoch) {
                active_table = None;
                active_csv_headers = None;
                for metric in yolo_metrics {
                    push_deduped(
                        metric,
                        &mut results,
                        &mut seen_coord_metrics,
                        &mut last_uncoord_by_name,
                    );
                }
                prev_fast_skip_line = None;
                continue;
            }
            yolo_table.reset();
        }

        let feats = scan_line_features(trimmed.as_bytes());

        if let Some(border_kind) = classify_table_border_line(trimmed, &feats) {
            if border_kind == TableBorderKind::ClosingBottom {
                active_table = None;
            }
            active_csv_headers = None;
            prev_fast_skip_line = None;
            continue;
        }

        if feats.has_lbracket
            && feats.has_eq_or_colon
            && let Some(coco_metrics) = try_extract_coco_eval_line(trimmed, banner_epoch)
        {
            active_table = None;
            active_csv_headers = None;
            for metric in coco_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_by_name,
                );
            }
            prev_fast_skip_line = Some(trimmed);
            continue;
        }

        if feats.has_lbracket
            && feats.has_eq_or_colon
            && let Some(dgs_metrics) = try_extract_3dgs_eval_line(trimmed, banner_epoch)
        {
            active_table = None;
            active_csv_headers = None;
            let can_skip = !has_conflicting_same_name_uncoord(&dgs_metrics);
            for metric in dgs_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_by_name,
                );
            }
            prev_fast_skip_line = can_skip.then_some(trimmed);
            continue;
        }

        if !feats.has_eq_or_colon
            && feats.pipe_count >= 1
            && let Some((pipe_metrics, line_epoch)) =
                try_extract_pipe_kv_line(trimmed, banner_epoch, feats.has_percent)
        {
            active_table = None;
            active_csv_headers = None;
            if pipe_metrics.is_empty()
                && let Some(ep) = line_epoch
            {
                banner_epoch = Some(ep);
            }
            let can_skip = !has_conflicting_same_name_uncoord(&pipe_metrics);
            for metric in pipe_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_by_name,
                );
            }
            prev_fast_skip_line = can_skip.then_some(trimmed);
            continue;
        }

        if feats.has_table_bar
            && let Some(table_metrics) =
                try_parse_table_line(trimmed, &mut active_table, banner_epoch)
        {
            active_csv_headers = None;
            prev_fast_skip_line = None;
            for metric in table_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_by_name,
                );
            }
            continue;
        }

        active_table = None;

        if feats.has_eq_or_colon
            && let Some(optuna_metrics) = try_extract_optuna_trial_line(trimmed, banner_epoch)
        {
            active_csv_headers = None;
            let can_skip = !has_conflicting_same_name_uncoord(&optuna_metrics);
            for metric in optuna_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_by_name,
                );
            }
            prev_fast_skip_line = can_skip.then_some(trimmed);
            continue;
        }

        let mut json_matched = false;
        if feats.has_lbrace
            && let Some(json_metrics) = try_extract_json_line(trimmed, banner_epoch)
        {
            json_matched = true;
            if !json_metrics.is_empty() || trimmed.starts_with('{') {
                active_csv_headers = None;
                let can_skip = !has_conflicting_same_name_uncoord(&json_metrics);
                for metric in json_metrics {
                    push_deduped(
                        metric,
                        &mut results,
                        &mut seen_coord_metrics,
                        &mut last_uncoord_by_name,
                    );
                }
                prev_fast_skip_line = can_skip.then_some(trimmed);
                continue;
            }
        }

        if !json_matched
            && feats.has_eq_or_colon
            && matches!(trimmed.as_bytes().first(), Some(b'"' | b'\''))
        {
            if let Some(quoted_metric) = try_extract_quoted_kv_line(trimmed, banner_epoch) {
                active_csv_headers = None;
                push_deduped(
                    quoted_metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_by_name,
                );
                prev_fast_skip_line = Some(trimmed);
                continue;
            }
            if is_quoted_kv_non_metric_literal(trimmed) {
                active_csv_headers = None;
                prev_fast_skip_line = Some(trimmed);
                continue;
            }
        }

        if feats.has_comma
            && !feats.has_eq_or_colon
            && feats.pipe_count == 0
            && !feats.has_lbrace
            && !feats.has_rbrace
        {
            if let Some(csv_metrics) =
                try_parse_csv_line(trimmed, &mut active_csv_headers, banner_epoch)
            {
                prev_fast_skip_line = None;
                for metric in csv_metrics {
                    push_deduped(
                        metric,
                        &mut results,
                        &mut seen_coord_metrics,
                        &mut last_uncoord_by_name,
                    );
                }
                continue;
            }
        } else {
            active_csv_headers = None;
        }

        if feats.has_eq_or_colon && is_hf_trainer_startup_banner_line(trimmed) {
            active_csv_headers = None;
            prev_fast_skip_line = Some(trimmed);
            continue;
        }

        if feats.has_tab
            && feats.has_eq_or_colon
            && let Some(gbdt_metrics) = try_extract_gbdt_line(trimmed, banner_epoch)
        {
            let can_skip = !has_conflicting_same_name_uncoord(&gbdt_metrics);
            for metric in gbdt_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_by_name,
                );
            }
            prev_fast_skip_line = can_skip.then_some(trimmed);
            continue;
        }

        if feats.has_lparen
            && let Some((avg_metrics, line_epoch)) = try_extract_average_meter_line(
                trimmed,
                banner_epoch,
                feats.has_percent,
                feats.has_lbracket,
            )
        {
            if !avg_metrics.is_empty() {
                let can_skip = !has_conflicting_same_name_uncoord(&avg_metrics);
                for metric in avg_metrics {
                    push_deduped(
                        metric,
                        &mut results,
                        &mut seen_coord_metrics,
                        &mut last_uncoord_by_name,
                    );
                }
                prev_fast_skip_line = can_skip.then_some(trimmed);
                continue;
            }
            if let Some(ep) = line_epoch {
                banner_epoch = Some(ep);
            }
        }

        if feats.has_eq_or_colon
            && feats.pipe_count >= 2
            && let Some((pipe_metrics, line_epoch)) =
                try_extract_pipe_kv_line(trimmed, banner_epoch, feats.has_percent)
        {
            if pipe_metrics.is_empty()
                && let Some(ep) = line_epoch
            {
                banner_epoch = Some(ep);
            }
            let can_skip = !has_conflicting_same_name_uncoord(&pipe_metrics);
            for metric in pipe_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_by_name,
                );
            }
            prev_fast_skip_line = can_skip.then_some(trimmed);
            continue;
        }

        if feats.pipe_count >= 1
            && let Some((fairseq_metrics, _)) =
                try_extract_fairseq_pipe_line(trimmed, banner_epoch, feats.has_percent)
        {
            let can_skip = !has_conflicting_same_name_uncoord(&fairseq_metrics);
            for metric in fairseq_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_by_name,
                );
            }
            prev_fast_skip_line = can_skip.then_some(trimmed);
            continue;
        }

        if !feats.has_eq_or_colon {
            let skip_banner = is_system_error_kv_skip_line(trimmed)
                || (feats.has_percent && is_incomplete_progress_bar_line(trimmed));
            if !skip_banner {
                let ep = if feats.has_lbracket {
                    parse_bracketed_coords(trimmed)
                        .epoch
                        .or_else(|| extract_bare_coord(trimmed, b"epoch"))
                } else {
                    extract_bare_coord(trimmed, b"epoch")
                };
                if let Some(ep) = ep {
                    banner_epoch = Some(ep);
                }
            }
            prev_fast_skip_line = Some(trimmed);
            continue;
        }

        if feats.has_lparen
            && feats.pipe_count == 0
            && !feats.has_lbrace
            && !feats.has_rbrace
            && let Some(labeled_metric) = try_extract_labeled_unit_colon_line(trimmed, banner_epoch)
        {
            push_deduped(
                labeled_metric,
                &mut results,
                &mut seen_coord_metrics,
                &mut last_uncoord_by_name,
            );
            prev_fast_skip_line = Some(trimmed);
            continue;
        }

        if feats.pipe_count == 0
            && !feats.has_lbrace
            && !feats.has_rbrace
            && let Some(step_metrics) = try_extract_step_comma_multiword_line(trimmed, banner_epoch)
        {
            for metric in step_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_by_name,
                );
            }
            prev_fast_skip_line = Some(trimmed);
            continue;
        }

        if feats.pipe_count == 0
            && !feats.has_lbrace
            && !feats.has_rbrace
            && let Some(multiword_metrics) =
                try_extract_multiword_metric_line(trimmed, banner_epoch, feats.has_lparen)
        {
            for metric in multiword_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_by_name,
                );
            }
            prev_fast_skip_line = Some(trimmed);
            continue;
        }

        let is_chunk_head_line = line_idx == 0 && lines.len() > 1;
        let (kv_metrics, line_epoch, had_metrics) = extract_kv_line(
            trimmed,
            banner_epoch,
            is_chunk_head_line,
            feats.has_percent,
            feats.has_lbracket,
            feats.has_lparen,
        );
        if !had_metrics && let Some(ep) = line_epoch {
            banner_epoch = Some(ep);
        }
        let can_skip = !is_chunk_head_line && !has_conflicting_same_name_uncoord(&kv_metrics);
        for metric in kv_metrics {
            push_deduped(
                metric,
                &mut results,
                &mut seen_coord_metrics,
                &mut last_uncoord_by_name,
            );
        }
        prev_fast_skip_line = can_skip.then_some(trimmed);
    }

    results
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GbdtPrefixKind {
    Bracketed,
    Colon,
}

fn try_extract_gbdt_line(line: &str, banner_epoch: Option<i64>) -> Option<Vec<ExtractedMetric>> {
    let trimmed = line.trim();
    let first = *trimmed.as_bytes().first()?;
    if first != b'[' && !first.is_ascii_digit() {
        return None;
    }
    let (head, rest) = trimmed.split_once('\t')?;
    let (kind, step) = if let Some(inner) = head.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
    {
        if inner.is_empty() || !inner.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        (GbdtPrefixKind::Bracketed, inner.parse::<i64>().ok()?)
    } else {
        let digits = head.strip_suffix(':')?;
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        (GbdtPrefixKind::Colon, digits.parse::<i64>().ok()?)
    };

    let mut metrics = Vec::new();
    for raw_seg in rest.split('\t') {
        let seg = raw_seg.trim();
        if seg.is_empty() {
            continue;
        }
        let Some((raw_key, raw_val)) = seg.split_once(':') else {
            continue;
        };
        match kind {
            GbdtPrefixKind::Bracketed => {
                let name = if let Some((raw_dataset, raw_metric)) = raw_key.split_once("'s ") {
                    let dataset_norm = normalize_gbdt_token(raw_dataset);
                    let metric_norm = normalize_gbdt_token(raw_metric);
                    if dataset_norm.is_empty() || metric_norm.is_empty() {
                        continue;
                    }
                    format!("{dataset_norm}/{metric_norm}")
                } else {
                    let key_trimmed = raw_key.trim();
                    if key_trimmed.is_empty() {
                        continue;
                    }
                    key_trimmed.to_ascii_lowercase()
                };
                if is_step_key(&name)
                    || is_epoch_key(&name)
                    || is_ignored_key(&name)
                    || !name.bytes().all(is_key_char)
                    || !is_valid_metric_key(&name)
                {
                    continue;
                }
                let val_token = trim_value_punctuation(raw_val.trim());
                let Some(parsed) = parse_metric_value(val_token) else {
                    continue;
                };
                metrics.push(build_metric(name, Some(step), banner_epoch, parsed));
            }
            GbdtPrefixKind::Colon => {
                let key_trimmed = raw_key.trim();
                if key_trimmed.is_empty() {
                    continue;
                }
                let name = key_trimmed.to_ascii_lowercase();
                if matches!(name.as_str(), "total" | "remaining")
                    || is_step_key(&name)
                    || is_epoch_key(&name)
                    || is_ignored_key(&name)
                    || !name.bytes().all(is_key_char)
                    || !is_valid_metric_key(&name)
                {
                    continue;
                }
                let val_body = strip_catboost_iter_annotation(raw_val.trim());
                let val_token = trim_value_punctuation(val_body);
                let Some(parsed) = parse_metric_value(val_token) else {
                    continue;
                };
                metrics.push(build_metric(name, Some(step), banner_epoch, parsed));
            }
        }
    }

    if metrics.is_empty() {
        None
    } else {
        Some(metrics)
    }
}

fn normalize_gbdt_token(raw: &str) -> String {
    let trimmed = raw.trim();
    let mut out = String::with_capacity(trimmed.len());
    let mut in_space = false;
    for ch in trimmed.chars() {
        if ch.is_ascii_whitespace() {
            if !in_space && !out.is_empty() {
                out.push('_');
                in_space = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            in_space = false;
        }
    }
    out
}

fn strip_catboost_iter_annotation(val: &str) -> &str {
    if let Some((before, after)) = val.split_once('(') {
        let before_trimmed = before.trim();
        let after_trimmed = after.trim();
        if !before_trimmed.is_empty()
            && after_trimmed
                .strip_suffix(')')
                .is_some_and(|inner| !inner.trim().is_empty())
        {
            return before_trimmed;
        }
    }
    val
}

fn try_extract_3dgs_eval_line(
    line: &str,
    banner_epoch: Option<i64>,
) -> Option<Vec<ExtractedMetric>> {
    if is_system_error_kv_skip_line(line) || starts_with_error_class_prefix(line) {
        return None;
    }
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut search_from = 0usize;

    while let Some(rel) = find_ascii_ci(&bytes[search_from..], b"iter") {
        let iter_pos = search_from + rel;
        search_from = iter_pos + 4;

        let mut left = iter_pos;
        while left > 0 && matches!(bytes[left - 1], b' ' | b'\t') {
            left -= 1;
        }
        if left == 0 || bytes[left - 1] != b'[' {
            continue;
        }

        let after_iter = iter_pos + 4;
        if after_iter >= n || !matches!(bytes[after_iter], b' ' | b'\t') {
            continue;
        }
        let digits_start = skip_ascii_hspaces(bytes, after_iter);
        let mut digits_end = digits_start;
        while digits_end < n && bytes[digits_end].is_ascii_digit() {
            digits_end += 1;
        }
        if digits_end == digits_start {
            continue;
        }
        let close_pos = skip_ascii_hspaces(bytes, digits_end);
        if close_pos >= n || bytes[close_pos] != b']' {
            continue;
        }
        let Ok(step_u64) = line[digits_start..digits_end].parse::<u64>() else {
            continue;
        };
        let Ok(step) = i64::try_from(step_u64) else {
            continue;
        };

        let eval_pos = skip_ascii_hspaces(bytes, close_pos + 1);
        if !starts_with_ascii_ci(&bytes[eval_pos..], b"evaluating") {
            continue;
        }
        let after_eval = eval_pos + 10;
        if after_eval >= n || !matches!(bytes[after_eval], b' ' | b'\t') {
            continue;
        }
        let split_start = skip_ascii_hspaces(bytes, after_eval);
        let mut split_end = split_start;
        while split_end < n
            && (bytes[split_end].is_ascii_alphanumeric() || matches!(bytes[split_end], b'_' | b'-'))
        {
            split_end += 1;
        }
        let split_len = split_end - split_start;
        if split_len == 0
            || split_len > 32
            || !bytes[split_start..split_end]
                .iter()
                .any(u8::is_ascii_alphanumeric)
        {
            continue;
        }
        let colon_pos = skip_ascii_hspaces(bytes, split_end);
        if colon_pos >= n || bytes[colon_pos] != b':' {
            continue;
        }

        let split_lower = line[split_start..split_end].to_ascii_lowercase();
        let tail = &line[colon_pos + 1..];
        let tokens: Vec<&str> = tail.split_ascii_whitespace().collect();
        let mut metrics = Vec::new();
        let mut key_buf = [0u8; 64];
        let mut idx = 0usize;

        while idx + 1 < tokens.len() {
            let key_tok = tokens[idx];
            if key_tok.is_ascii() && (2..=16).contains(&key_tok.len()) {
                let key_lower = lowercase_ascii_into(key_tok.as_bytes(), &mut key_buf);
                if is_known_3dgs_metric_key(key_lower) {
                    let raw_val_tok = tokens[idx + 1];
                    let val_tok = trim_value_punctuation(raw_val_tok);
                    if let Some(mut parsed) = parse_metric_value(val_tok) {
                        let had_trailing_sep = raw_val_tok.ends_with([',', ';']);
                        idx += 2;
                        if !had_trailing_sep
                            && let ParsedValue::Finite { value, unit: None } = parsed
                            && idx < tokens.len()
                            && let Some(unit) =
                                parse_3dgs_spaced_unit(trim_value_punctuation(tokens[idx]))
                        {
                            parsed = ParsedValue::Finite {
                                value,
                                unit: Some(unit),
                            };
                            idx += 1;
                        }
                        metrics.push(build_metric(
                            format!("{split_lower}/{key_lower}"),
                            Some(step),
                            banner_epoch,
                            parsed,
                        ));
                        continue;
                    }
                }
            }
            idx += 1;
        }

        if !metrics.is_empty() {
            return Some(metrics);
        }
    }

    None
}

fn is_known_3dgs_metric_key(key: &str) -> bool {
    matches!(
        key,
        "l1" | "l2"
            | "psnr"
            | "ssim"
            | "lpips"
            | "mse"
            | "mae"
            | "rmse"
            | "fid"
            | "iou"
            | "miou"
            | "ap"
            | "map"
            | "f1"
            | "loss"
            | "acc"
            | "accuracy"
            | "precision"
            | "recall"
            | "snr"
            | "sdr"
    )
}

fn parse_3dgs_spaced_unit(token: &str) -> Option<&'static str> {
    if token.eq_ignore_ascii_case("db") {
        return Some("dB");
    }
    if token == "%" {
        return Some("%");
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CocoMetricKind {
    Ap,
    Ar,
}

fn try_extract_coco_eval_line(
    line: &str,
    banner_epoch: Option<i64>,
) -> Option<Vec<ExtractedMetric>> {
    let at_bracket = line.find("@[")?;
    let prefix = &line[..at_bracket];
    let avg_pos = find_ascii_ci(prefix.as_bytes(), b"average ")?;
    let after_avg = prefix[avg_pos + 8..].trim_start();

    let (kind, after_kind) = if starts_with_ascii_ci(after_avg.as_bytes(), b"precision") {
        (CocoMetricKind::Ap, &after_avg[9..])
    } else if starts_with_ascii_ci(after_avg.as_bytes(), b"recall") {
        (CocoMetricKind::Ar, &after_avg[6..])
    } else {
        return None;
    };

    if !is_valid_coco_kind_suffix(after_kind, kind) {
        return None;
    }

    let after_open = &line[at_bracket + 2..];
    let close_rel = after_open.find(']')?;
    let spec_str = &after_open[..close_rel];
    let after_close = after_open[close_rel + 1..].trim_start();
    let val_part = after_close.strip_prefix('=')?.trim();

    let mut iou: Option<String> = None;
    let mut area: Option<String> = None;
    let mut max_dets: Option<String> = None;

    for seg in spec_str.split('|') {
        let seg_trimmed = seg.trim();
        if seg_trimmed.is_empty() {
            continue;
        }
        let (raw_key, raw_val) = seg_trimmed.split_once('=')?;
        let key = raw_key.trim();
        let val = raw_val.trim();
        if val.is_empty() {
            return None;
        }
        if key.eq_ignore_ascii_case("iou") {
            iou = Some(val.to_ascii_lowercase());
        } else if key.eq_ignore_ascii_case("area") {
            area = Some(val.to_ascii_lowercase());
        } else if key.eq_ignore_ascii_case("maxdets") {
            max_dets = Some(val.to_ascii_lowercase());
        }
    }

    let iou_str = iou.as_deref()?;
    let area_str = area.as_deref()?;

    let val_token = val_part.split_ascii_whitespace().next().unwrap_or("");
    let Some(parsed) = parse_metric_value(trim_value_punctuation(val_token)) else {
        return Some(Vec::new());
    };
    if let ParsedValue::Finite { value, .. } = parsed
        && value < 0.0
    {
        return Some(Vec::new());
    }

    let metric_name = format_coco_metric_name(kind, iou_str, area_str, max_dets.as_deref());
    Some(vec![build_metric(metric_name, None, banner_epoch, parsed)])
}

fn is_valid_coco_kind_suffix(after_kind: &str, kind: CocoMetricKind) -> bool {
    let trimmed = after_kind.trim();
    if trimmed.is_empty() {
        return true;
    }
    if let Some(inner) = trimmed.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
        let tag = inner.trim();
        return match kind {
            CocoMetricKind::Ap => tag.eq_ignore_ascii_case("ap"),
            CocoMetricKind::Ar => tag.eq_ignore_ascii_case("ar"),
        };
    }
    false
}

fn format_coco_metric_name(
    kind: CocoMetricKind,
    iou: &str,
    area: &str,
    max_dets: Option<&str>,
) -> String {
    match kind {
        CocoMetricKind::Ap => {
            if iou == "0.50:0.95" && area == "all" && matches!(max_dets, None | Some("100")) {
                return "coco/ap".to_owned();
            }
            if (iou == "0.50" || iou == "0.5") && area == "all" {
                return "coco/ap50".to_owned();
            }
            if iou == "0.75" && area == "all" {
                return "coco/ap75".to_owned();
            }
            if iou == "0.50:0.95" {
                match area {
                    "small" => return "coco/aps".to_owned(),
                    "medium" => return "coco/apm".to_owned(),
                    "large" => return "coco/apl".to_owned(),
                    _ => {}
                }
            }
            format_coco_fallback_name("ap", iou, area, max_dets)
        }
        CocoMetricKind::Ar => {
            if iou == "0.50:0.95" {
                match area {
                    "all" => {
                        if let Some(md) = max_dets
                            && !md.is_empty()
                            && md.bytes().all(|b| b.is_ascii_alphanumeric())
                        {
                            return format!("coco/ar{md}");
                        }
                        return "coco/ar".to_owned();
                    }
                    "small" => return "coco/ars".to_owned(),
                    "medium" => return "coco/arm".to_owned(),
                    "large" => return "coco/arl".to_owned(),
                    _ => {}
                }
            }
            format_coco_fallback_name("ar", iou, area, max_dets)
        }
    }
}

fn format_coco_fallback_name(
    prefix: &str,
    iou: &str,
    area: &str,
    max_dets: Option<&str>,
) -> String {
    let iou_norm = normalize_coco_token(iou);
    let area_norm = normalize_coco_token(area);
    match max_dets.map(normalize_coco_token) {
        Some(md_norm) if !md_norm.is_empty() => {
            format!("coco/{prefix}_{iou_norm}_{area_norm}_{md_norm}")
        }
        _ => format!("coco/{prefix}_{iou_norm}_{area_norm}"),
    }
}

fn normalize_coco_token(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut last_underscore = true;
    for &b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-') {
            out.push(b.to_ascii_lowercase() as char);
            last_underscore = false;
        } else if !last_underscore {
            out.push('_');
            last_underscore = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

fn strip_wandb_prefix(trimmed: &str) -> Option<&str> {
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 6 && matches!(bytes[0], b'w' | b'W') && starts_with_ascii_ci(bytes, b"wandb:")
    {
        Some(trimmed[6..].trim())
    } else {
        None
    }
}

fn is_wandb_summary_terminator(body: &str) -> bool {
    if body.is_empty() {
        return true;
    }
    let bytes = body.as_bytes();
    starts_with_ascii_ci(bytes, b"run history:")
        || starts_with_ascii_ci(bytes, b"synced ")
        || starts_with_ascii_ci(bytes, b"view ")
        || starts_with_ascii_ci(bytes, b"find ")
        || starts_with_ascii_ci(bytes, b"syncing ")
        || starts_with_ascii_ci(bytes, b"waiting ")
}

fn parse_wandb_summary_metric(body: &str, banner_epoch: Option<i64>) -> Option<ExtractedMetric> {
    let mut tokens = body.split_whitespace();
    let raw_key = tokens.next()?;
    let raw_val = tokens.next()?;
    if tokens.next().is_some() {
        return None;
    }
    if raw_key.starts_with('_') || raw_key.len() < 2 || raw_key.len() > 64 {
        return None;
    }
    let key_lower = raw_key.to_ascii_lowercase();
    if is_step_key(&key_lower)
        || is_epoch_key(&key_lower)
        || is_ignored_key(&key_lower)
        || !is_valid_metric_key(&key_lower)
    {
        return None;
    }
    let parsed = parse_metric_value(raw_val)?;
    Some(build_metric(key_lower, None, banner_epoch, parsed))
}

enum SklearnReportLine {
    Aggregate(Vec<ExtractedMetric>),
    ClassRow,
    NotReport,
}

fn is_sklearn_report_header(trimmed: &str) -> bool {
    if !matches!(trimmed.as_bytes().first(), Some(b'p' | b'P')) {
        return false;
    }
    let mut tokens = trimmed.split_ascii_whitespace();
    let Some(t0) = tokens.next() else {
        return false;
    };
    let Some(t1) = tokens.next() else {
        return false;
    };
    let Some(t2) = tokens.next() else {
        return false;
    };
    let Some(t3) = tokens.next() else {
        return false;
    };
    tokens.next().is_none()
        && t0.eq_ignore_ascii_case("precision")
        && t1.eq_ignore_ascii_case("recall")
        && t2.eq_ignore_ascii_case("f1-score")
        && t3.eq_ignore_ascii_case("support")
}

fn is_ascii_uint(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|b| b.is_ascii_digit()) && token.parse::<u64>().is_ok()
}

fn parse_sklearn_report_line(trimmed: &str, banner_epoch: Option<i64>) -> SklearnReportLine {
    let tokens: Vec<&str> = trimmed.split_ascii_whitespace().collect();
    let n = tokens.len();

    if n == 3
        && tokens[0].eq_ignore_ascii_case("accuracy")
        && is_ascii_uint(tokens[2])
        && let Some(acc) = parse_strict_finite_f64(tokens[1])
    {
        return SklearnReportLine::Aggregate(vec![build_metric(
            "accuracy".to_owned(),
            None,
            banner_epoch,
            ParsedValue::Finite {
                value: acc,
                unit: None,
            },
        )]);
    }

    if n == 6
        && tokens[1].eq_ignore_ascii_case("avg")
        && is_ascii_uint(tokens[5])
        && let (Some(precision), Some(recall), Some(f1)) = (
            parse_strict_finite_f64(tokens[2]),
            parse_strict_finite_f64(tokens[3]),
            parse_strict_finite_f64(tokens[4]),
        )
    {
        let prefix = if tokens[0].eq_ignore_ascii_case("macro") {
            Some("macro_avg")
        } else if tokens[0].eq_ignore_ascii_case("weighted") {
            Some("weighted_avg")
        } else if tokens[0].eq_ignore_ascii_case("micro") {
            Some("micro_avg")
        } else {
            None
        };
        if let Some(prefix) = prefix {
            return SklearnReportLine::Aggregate(vec![
                build_metric(
                    format!("{prefix}_precision"),
                    None,
                    banner_epoch,
                    ParsedValue::Finite {
                        value: precision,
                        unit: None,
                    },
                ),
                build_metric(
                    format!("{prefix}_recall"),
                    None,
                    banner_epoch,
                    ParsedValue::Finite {
                        value: recall,
                        unit: None,
                    },
                ),
                build_metric(
                    format!("{prefix}_f1"),
                    None,
                    banner_epoch,
                    ParsedValue::Finite {
                        value: f1,
                        unit: None,
                    },
                ),
            ]);
        }
    }

    if n >= 5
        && is_ascii_uint(tokens[n - 1])
        && parse_strict_finite_f64(tokens[n - 4]).is_some()
        && parse_strict_finite_f64(tokens[n - 3]).is_some()
        && parse_strict_finite_f64(tokens[n - 2]).is_some()
        && !tokens[..n - 4]
            .iter()
            .any(|t| t.contains('=') || t.contains('|') || t.contains('{') || t.contains('}'))
    {
        return SklearnReportLine::ClassRow;
    }

    SklearnReportLine::NotReport
}

#[derive(Default)]
struct YoloEvalTableState {
    cols: Option<Vec<String>>,
}

impl YoloEvalTableState {
    fn is_active(&self) -> bool {
        self.cols.is_some()
    }

    fn cols(&self) -> Option<&[String]> {
        self.cols.as_deref()
    }

    fn set_cols(&mut self, cols: Vec<String>) {
        self.cols = Some(cols);
    }

    fn reset(&mut self) {
        self.cols = None;
    }
}

fn try_parse_yolo_eval_header(trimmed: &str) -> Option<Vec<String>> {
    if !matches!(trimmed.as_bytes().first(), Some(b'c' | b'C')) {
        return None;
    }
    let header_part = trimmed.split(':').next().unwrap_or(trimmed).trim();
    if header_part.contains(['|', '=', '{', '}', ',']) {
        return None;
    }
    let tokens: Vec<&str> = header_part.split_ascii_whitespace().collect();
    if tokens.len() < 4
        || !tokens[0].eq_ignore_ascii_case("class")
        || !tokens[1].eq_ignore_ascii_case("images")
        || !tokens[2].eq_ignore_ascii_case("instances")
    {
        return None;
    }

    let mut current_group: Option<String> = None;
    let mut groups_seen: Vec<String> = Vec::new();
    let mut raw_cols: Vec<(Option<String>, String)> = Vec::new();
    let mut has_map50 = false;

    for &tok in &tokens[3..] {
        if let Some((group_raw, after_open)) = tok.split_once('(') {
            if current_group.is_some()
                || group_raw.is_empty()
                || group_raw.len() > 16
                || !group_raw.bytes().all(|b| b.is_ascii_alphabetic())
            {
                return None;
            }
            let group_lower = group_raw.to_ascii_lowercase();
            if !groups_seen.contains(&group_lower) {
                groups_seen.push(group_lower.clone());
            }
            current_group = Some(group_lower);

            let (inner, closed_here) = match after_open.strip_suffix(')') {
                Some(stripped) => (stripped, true),
                None => (after_open, false),
            };
            if inner.contains(['(', ')']) {
                return None;
            }
            if !inner.is_empty() {
                let col_norm = normalize_yolo_col_name(inner)?;
                if col_norm == "map50" {
                    has_map50 = true;
                }
                raw_cols.push((current_group.clone(), col_norm));
            }
            if closed_here {
                current_group = None;
            }
        } else if let Some(inner) = tok.strip_suffix(')') {
            if current_group.is_none() || inner.contains(['(', ')']) {
                return None;
            }
            if !inner.is_empty() {
                let col_norm = normalize_yolo_col_name(inner)?;
                if col_norm == "map50" {
                    has_map50 = true;
                }
                raw_cols.push((current_group.clone(), col_norm));
            }
            current_group = None;
        } else {
            if tok.contains(['(', ')']) {
                return None;
            }
            let col_norm = normalize_yolo_col_name(tok)?;
            if col_norm == "map50" {
                has_map50 = true;
            }
            raw_cols.push((current_group.clone(), col_norm));
        }
    }

    if !has_map50 || current_group.is_some() || !(1..=12).contains(&raw_cols.len()) {
        return None;
    }

    let qualify_groups = groups_seen.len() >= 2;
    let mut out = Vec::with_capacity(raw_cols.len());
    for (group, col) in raw_cols {
        let name = if qualify_groups {
            match group {
                Some(g) => format!("{g}_{col}"),
                None => col,
            }
        } else {
            col
        };
        if out.contains(&name) {
            return None;
        }
        out.push(name);
    }

    Some(out)
}

fn normalize_yolo_col_name(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    if bytes.is_empty() || bytes.len() > 24 || !bytes[0].is_ascii_alphabetic() {
        return None;
    }
    let mut out = String::with_capacity(bytes.len());
    let mut prev_underscore = false;
    for &b in bytes {
        if b.is_ascii_alphanumeric() {
            out.push(b.to_ascii_lowercase() as char);
            prev_underscore = false;
        } else if matches!(b, b'-' | b'_') {
            if !prev_underscore && !out.is_empty() {
                out.push('_');
                prev_underscore = true;
            }
        } else {
            return None;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() || !out.as_bytes()[out.len() - 1].is_ascii_alphanumeric() {
        return None;
    }
    Some(out)
}

fn parse_yolo_eval_row(
    trimmed: &str,
    cols: &[String],
    banner_epoch: Option<i64>,
) -> Option<Vec<ExtractedMetric>> {
    if trimmed.contains(['|', '=', ':', '{', '}']) {
        return None;
    }
    let tokens: Vec<&str> = trimmed.split_ascii_whitespace().collect();
    let tail_len = 2 + cols.len();
    if tokens.len() <= tail_len {
        return None;
    }
    let class_len = tokens.len() - tail_len;
    if !(1..=3).contains(&class_len) {
        return None;
    }

    if !is_ascii_uint(tokens[class_len]) || !is_ascii_uint(tokens[class_len + 1]) {
        return None;
    }

    let mut parsed_vals = Vec::with_capacity(cols.len());
    for &tok in &tokens[class_len + 2..] {
        let parsed = parse_metric_value(tok)?;
        parsed_vals.push(parsed);
    }

    let class_lower = normalize_yolo_class_label(&tokens[..class_len])?;
    let mut out = Vec::with_capacity(cols.len());
    for (col, parsed) in cols.iter().zip(parsed_vals) {
        let full_name = format!("{class_lower}/{col}");
        if !is_ignored_key(&full_name) && is_valid_metric_key(&full_name) {
            out.push(build_metric(full_name, None, banner_epoch, parsed));
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn normalize_yolo_class_label(tokens: &[&str]) -> Option<String> {
    if tokens.is_empty() {
        return None;
    }
    let first_bytes = tokens[0].as_bytes();
    if first_bytes.is_empty() || !first_bytes[0].is_ascii_alphabetic() {
        return None;
    }
    let mut out = String::new();
    let mut prev_underscore = false;
    for (idx, &tok) in tokens.iter().enumerate() {
        if idx > 0 && !prev_underscore && !out.is_empty() {
            out.push('_');
            prev_underscore = true;
        }
        let bytes = tok.as_bytes();
        if bytes.is_empty() {
            return None;
        }
        for &b in bytes {
            if b.is_ascii_alphanumeric() {
                out.push(b.to_ascii_lowercase() as char);
                prev_underscore = false;
            } else if matches!(b, b'-' | b'_') {
                if !prev_underscore && !out.is_empty() {
                    out.push('_');
                    prev_underscore = true;
                }
            } else {
                return None;
            }
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() || out.len() > 48 || !out.as_bytes()[out.len() - 1].is_ascii_alphanumeric() {
        return None;
    }
    Some(out)
}

fn try_extract_labeled_unit_colon_line(
    line: &str,
    banner_epoch: Option<i64>,
) -> Option<ExtractedMetric> {
    if is_system_error_kv_skip_line(line)
        || starts_with_error_class_prefix(line)
        || line.contains("://")
        || line.contains('=')
        || line.contains('|')
    {
        return None;
    }
    let (raw_lhs, raw_rhs) = line.split_once(':')?;
    if raw_rhs.contains(':') {
        return None;
    }
    let rhs = raw_rhs.trim();
    if rhs.is_empty() || rhs.bytes().any(|b| b.is_ascii_whitespace()) {
        return None;
    }
    let parsed = parse_metric_value(rhs)?;

    let lhs = raw_lhs.trim();
    let without_close = lhs.strip_suffix(')')?;
    let open_pos = without_close.rfind('(')?;
    let label_raw = without_close[..open_pos].trim();
    let unit_raw = without_close[open_pos + 1..].trim();
    if label_raw.is_empty()
        || unit_raw.is_empty()
        || label_raw.contains(['(', ')'])
        || unit_raw.contains(['(', ')'])
    {
        return None;
    }
    let unit = parse_unit_suffix(unit_raw)?;

    let name = normalize_labeled_unit_metric_name(label_raw)?;
    if is_step_key(&name)
        || is_epoch_key(&name)
        || is_ignored_key(&name)
        || !is_valid_metric_key(&name)
    {
        return None;
    }

    let adjusted = match parsed {
        ParsedValue::Finite { value, unit: None } => ParsedValue::Finite {
            value,
            unit: Some(unit),
        },
        other => other,
    };
    Some(build_metric(name, None, banner_epoch, adjusted))
}

fn normalize_labeled_unit_metric_name(label_raw: &str) -> Option<String> {
    let words: Vec<&str> = label_raw.split_ascii_whitespace().collect();
    if !(2..=5).contains(&words.len()) {
        return None;
    }
    if !words[0].as_bytes()[0].is_ascii_alphabetic() || is_labeled_unit_forbidden_lead(words[0]) {
        return None;
    }

    let mut out = String::with_capacity(label_raw.len());
    let mut prev_underscore = false;
    for (idx, &word) in words.iter().enumerate() {
        let bytes = word.as_bytes();
        if bytes.is_empty()
            || !bytes[0].is_ascii_alphanumeric()
            || !bytes[bytes.len() - 1].is_ascii_alphanumeric()
            || word.contains("..")
            || looks_like_error_key(word)
        {
            return None;
        }
        if idx > 0 && !prev_underscore {
            out.push('_');
            prev_underscore = true;
        }
        for &b in bytes {
            if b.is_ascii_alphanumeric() || b == b'.' {
                out.push(b.to_ascii_lowercase() as char);
                prev_underscore = false;
            } else if matches!(b, b'-' | b'_') {
                if !prev_underscore && !out.is_empty() {
                    out.push('_');
                    prev_underscore = true;
                }
            } else {
                return None;
            }
        }
    }

    while out.ends_with('_') {
        out.pop();
    }
    if out.len() < 2 || out.len() > 64 {
        return None;
    }
    Some(out)
}

fn is_labeled_unit_forbidden_lead(first_word: &str) -> bool {
    let lower = first_word.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "warning"
            | "warn"
            | "error"
            | "fatal"
            | "critical"
            | "exception"
            | "traceback"
            | "note"
            | "notice"
            | "debug"
            | "info"
    )
}

fn try_extract_multiword_metric_line(
    line: &str,
    banner_epoch: Option<i64>,
    has_lparen: bool,
) -> Option<Vec<ExtractedMetric>> {
    if is_system_error_kv_skip_line(line)
        || starts_with_error_class_prefix(line)
        || line.contains("://")
        || line.contains('|')
    {
        return None;
    }
    let (raw_lhs, raw_rhs) = split_multiword_metric_kv(line)?;
    let rhs = raw_rhs.trim();
    if rhs.is_empty() {
        return None;
    }
    let parsed = if has_lparen {
        let (frac_val, consumed_end) = try_parse_kv_fraction_percent(rhs, rhs.as_bytes(), 0)?;
        if consumed_end != rhs.len() {
            return None;
        }
        frac_val
    } else {
        parse_metric_value(rhs)?
    };

    let lhs = raw_lhs.trim();
    if lhs.is_empty() || lhs.contains(['(', ')']) {
        return None;
    }
    let words: Vec<&str> = lhs.split_ascii_whitespace().collect();
    if !(2..=4).contains(&words.len()) {
        return None;
    }

    let normalized = normalize_multiword_metric_name(&words)?;
    if is_ignored_key(&normalized) || is_step_key(&normalized) || is_epoch_key(&normalized) {
        return Some(Vec::new());
    }
    if words.len() > 3 {
        return None;
    }

    let first_lower = words[0].to_ascii_lowercase();
    if first_lower == "total"
        || is_labeled_unit_forbidden_lead(words[0])
        || is_multiword_forbidden_prose_lead(&first_lower)
    {
        return None;
    }

    let last_lower = words[words.len() - 1].to_ascii_lowercase();
    if !is_multiword_ml_head_token(&last_lower) {
        return None;
    }

    if words.len() == 3 && !is_multiword_three_word_qualifier(&first_lower) {
        return None;
    }

    if !is_valid_metric_key(&normalized) {
        return None;
    }

    Some(vec![build_metric(normalized, None, banner_epoch, parsed)])
}

fn split_multiword_metric_kv(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut eq_pos: Option<usize> = None;
    let mut colon_count = 0usize;
    let mut first_colon = 0usize;
    let mut second_colon = 0usize;

    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'=' {
            if eq_pos.is_some() {
                return None;
            }
            eq_pos = Some(idx);
        } else if b == b':' {
            colon_count += 1;
            if colon_count == 1 {
                first_colon = idx;
            } else if colon_count == 2 {
                second_colon = idx;
            } else {
                return None;
            }
        }
    }

    if let Some(eq) = eq_pos {
        let lhs = &line[..eq];
        let rhs = &line[eq + 1..];
        if colon_count == 0 {
            return Some((lhs, rhs));
        }
        if colon_count == 1 && first_colon < eq && lhs_ends_with_at_iou_range(lhs.trim_end()) {
            return Some((lhs, rhs));
        }
        return None;
    }

    match colon_count {
        1 => Some((&line[..first_colon], &line[first_colon + 1..])),
        2 => {
            let lhs = &line[..second_colon];
            if lhs_ends_with_at_iou_range(lhs.trim_end()) {
                Some((lhs, &line[second_colon + 1..]))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn lhs_ends_with_at_iou_range(lhs: &str) -> bool {
    let Some(last_word) = lhs.split_ascii_whitespace().next_back() else {
        return false;
    };
    let Some((_, threshold)) = last_word.split_once('@') else {
        return false;
    };
    let Some((low, high)) = threshold.split_once(':') else {
        return false;
    };
    is_iou_threshold_token(low) && is_iou_threshold_token(high)
}

fn is_valid_multiword_at_threshold(threshold: &str) -> bool {
    if let Some((low, high)) = threshold.split_once(':') {
        is_iou_threshold_token(low) && is_iou_threshold_token(high)
    } else {
        is_iou_threshold_token(threshold)
    }
}

fn normalize_multiword_metric_name(words: &[&str]) -> Option<String> {
    if !(2..=4).contains(&words.len()) {
        return None;
    }
    if !words[0].as_bytes()[0].is_ascii_alphabetic() || is_labeled_unit_forbidden_lead(words[0]) {
        return None;
    }

    let total_len: usize = words.iter().map(|w| w.len() + 1).sum();
    let mut out = String::with_capacity(total_len);
    let mut prev_underscore = false;
    let last_idx = words.len() - 1;

    for (idx, &word) in words.iter().enumerate() {
        let bytes = word.as_bytes();
        if bytes.is_empty()
            || !bytes[0].is_ascii_alphanumeric()
            || !bytes[bytes.len() - 1].is_ascii_alphanumeric()
            || word.contains("..")
            || looks_like_error_key(word)
        {
            return None;
        }
        if idx > 0 && !prev_underscore {
            out.push('_');
            prev_underscore = true;
        }
        if idx == last_idx
            && let Some((stem, threshold)) = word.split_once('@')
        {
            let stem_bytes = stem.as_bytes();
            if stem_bytes.is_empty()
                || !stem_bytes[0].is_ascii_alphanumeric()
                || !stem_bytes[stem_bytes.len() - 1].is_ascii_alphanumeric()
                || !is_valid_multiword_at_threshold(threshold)
            {
                return None;
            }
            for &b in stem_bytes {
                if b.is_ascii_alphanumeric() {
                    out.push(b.to_ascii_lowercase() as char);
                    prev_underscore = false;
                } else if matches!(b, b'-' | b'_') {
                    if !prev_underscore && !out.is_empty() {
                        out.push('_');
                        prev_underscore = true;
                    }
                } else {
                    return None;
                }
            }
            while out.ends_with('_') {
                out.pop();
            }
            out.push('@');
            out.push_str(threshold);
            prev_underscore = false;
            continue;
        }
        for &b in bytes {
            if b.is_ascii_alphanumeric() || b == b'.' {
                out.push(b.to_ascii_lowercase() as char);
                prev_underscore = false;
            } else if matches!(b, b'-' | b'_') {
                if !prev_underscore && !out.is_empty() {
                    out.push('_');
                    prev_underscore = true;
                }
            } else {
                return None;
            }
        }
    }

    while out.ends_with('_') {
        out.pop();
    }
    if out.len() < 2 || out.len() > 64 {
        return None;
    }
    Some(out)
}

fn is_multiword_ml_head_token(last_lower: &str) -> bool {
    if is_multiword_ml_head_noun(last_lower) {
        return true;
    }
    if let Some((stem, threshold)) = last_lower.split_once('@') {
        return (is_multiword_ml_head_noun(stem) || matches!(stem, "pass" | "hits" | "top"))
            && is_valid_multiword_at_threshold(threshold);
    }
    if let Some((stem, suffix)) = last_lower.split_once('-') {
        if !(1..=8).contains(&suffix.len()) || !suffix.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return false;
        }
        if is_multiword_ml_head_noun(stem) {
            return true;
        }
        if stem == "top" && suffix.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    false
}

fn is_multiword_forbidden_prose_lead(first_lower: &str) -> bool {
    matches!(
        first_lower,
        "elapsed"
            | "exit"
            | "return"
            | "file"
            | "path"
            | "line"
            | "rank"
            | "pid"
            | "port"
            | "seed"
            | "host"
            | "user"
            | "date"
            | "time"
            | "version"
            | "using"
            | "found"
            | "loaded"
            | "saved"
            | "finished"
            | "completed"
            | "running"
            | "starting"
            | "expected"
            | "got"
    )
}

fn is_multiword_ml_head_noun(last_lower: &str) -> bool {
    matches!(
        last_lower,
        "acc"
            | "accuracy"
            | "loss"
            | "f1"
            | "score"
            | "match"
            | "iou"
            | "miou"
            | "auc"
            | "auroc"
            | "auprc"
            | "bleu"
            | "rouge"
            | "meteor"
            | "cider"
            | "wer"
            | "cer"
            | "perplexity"
            | "ppl"
            | "psnr"
            | "ssim"
            | "lpips"
            | "fid"
            | "map"
            | "ap"
            | "ar"
            | "mrr"
            | "ndcg"
            | "rmse"
            | "mae"
            | "mse"
            | "r2"
            | "precision"
            | "recall"
            | "reward"
            | "return"
            | "entropy"
            | "latency"
            | "throughput"
            | "norm"
    )
}

fn is_multiword_three_word_qualifier(first_lower: &str) -> bool {
    matches!(
        first_lower,
        "mean"
            | "average"
            | "avg"
            | "macro"
            | "micro"
            | "weighted"
            | "val"
            | "valid"
            | "validation"
            | "test"
            | "train"
            | "eval"
            | "best"
            | "final"
            | "top-1"
            | "top-5"
            | "top1"
            | "top5"
    )
}

fn try_extract_pipe_kv_line(
    line: &str,
    banner_epoch: Option<i64>,
    has_percent: bool,
) -> Option<(Vec<ExtractedMetric>, Option<i64>)> {
    let unwrapped = unwrap_scalar_tensor_wrappers(line);
    let line = unwrapped.as_ref();
    if is_system_error_kv_skip_line(line)
        || starts_with_error_class_prefix(line)
        || (has_percent && has_progress_bar_marker(line))
    {
        return None;
    }

    let mut has_multi_word_kv = false;
    let mut has_space_multi_word_metric = false;
    let mut line_step: Option<i64> = None;
    let mut line_epoch: Option<i64> = None;
    let mut raw_pairs: Vec<(String, ParsedValue)> = Vec::new();

    for raw_seg in line.split('|') {
        let seg = raw_seg.trim();
        if seg.is_empty() {
            continue;
        }

        if seg.contains('[') {
            let bc = parse_bracketed_coords(seg);
            if let Some(ep) = bc.epoch {
                line_epoch = Some(ep);
            }
            if line_step.is_none()
                && let Some(st) = bc.step
            {
                line_step = Some(st);
            }
            if bc.skip_kv_span.is_some() {
                continue;
            }
        }

        if let Some((lhs, rhs)) = split_single_pipe_kv(seg)
            && let Some(col) = parse_table_header_cell(lhs)
        {
            if is_step_key(&col.name) {
                if let Some(coord) = parse_pipe_coord(rhs) {
                    line_step = Some(coord);
                    if is_multi_word_pipe_key(lhs) {
                        has_multi_word_kv = true;
                    }
                    continue;
                }
            } else if is_epoch_key(&col.name) {
                if let Some(coord) = parse_pipe_coord(rhs) {
                    line_epoch = Some(coord);
                    if is_multi_word_pipe_key(lhs) {
                        has_multi_word_kv = true;
                    }
                    continue;
                }
            } else if let Some(parsed) = parse_pipe_kv_value(rhs, col.default_unit) {
                if is_multi_word_pipe_key(lhs) {
                    has_multi_word_kv = true;
                }
                if !is_ignored_key(&col.name) && is_valid_metric_key(&col.name) {
                    raw_pairs.push((col.name, parsed));
                }
                continue;
            }
        }

        if split_single_pipe_kv(seg).is_none()
            && let Some((name, parsed)) = parse_pipe_space_multiword_metric(seg)
        {
            raw_pairs.push((name, parsed));
            has_space_multi_word_metric = true;
            continue;
        }

        if line_epoch.is_none() {
            line_epoch = extract_bare_coord(seg, b"epoch");
        }
        if line_step.is_none() {
            line_step = extract_bare_coord(seg, b"step")
                .or_else(|| extract_bare_coord(seg, b"iteration"))
                .or_else(|| extract_bare_coord(seg, b"iter"));
        }
    }

    if has_space_multi_word_metric
        && (line_step.is_some() || line_epoch.is_some() || raw_pairs.len() >= 2)
    {
        has_multi_word_kv = true;
    }

    if !has_multi_word_kv {
        return None;
    }

    let effective_epoch = line_epoch.or(banner_epoch);
    let mut metrics = Vec::with_capacity(raw_pairs.len());
    for (name, parsed) in raw_pairs {
        metrics.push(build_metric(name, line_step, effective_epoch, parsed));
    }

    Some((metrics, line_epoch))
}

fn try_extract_fairseq_pipe_line(
    line: &str,
    banner_epoch: Option<i64>,
    has_percent: bool,
) -> Option<(Vec<ExtractedMetric>, Option<i64>)> {
    if is_system_error_kv_skip_line(line)
        || starts_with_error_class_prefix(line)
        || (has_percent && has_progress_bar_marker(line))
    {
        return None;
    }

    let mut line_epoch: Option<i64> = None;
    let mut line_step: Option<i64> = None;
    let mut raw_pairs: Vec<(String, ParsedValue)> = Vec::new();
    let mut key_buf = [0u8; 64];

    for raw_seg in line.split('|') {
        let seg = raw_seg.trim();
        if seg.is_empty() || seg.contains(':') || seg.contains('=') {
            continue;
        }
        let mut tokens = seg.split_ascii_whitespace();
        let Some(raw_key) = tokens.next() else {
            continue;
        };
        let Some(raw_val) = tokens.next() else {
            continue;
        };
        if tokens.next().is_some() || raw_key.len() < 2 || raw_key.len() > 64 {
            continue;
        }
        let key_lower = lowercase_ascii_into(raw_key.as_bytes(), &mut key_buf);
        if key_lower == "epoch" {
            if let Some(coord) = parse_fairseq_coord_int(raw_val) {
                line_epoch = Some(coord);
            }
            continue;
        }
        if key_lower == "step" || key_lower == "num_updates" {
            if let Some(coord) = parse_fairseq_coord_int(raw_val) {
                line_step = Some(coord);
            }
            continue;
        }
        if is_known_fairseq_metric_key(key_lower)
            && let Some(parsed) = parse_metric_value(raw_val)
        {
            raw_pairs.push((key_lower.to_owned(), parsed));
        }
    }

    let has_coord = line_epoch.is_some() || line_step.is_some();
    if raw_pairs.is_empty() || (raw_pairs.len() < 2 && !has_coord) {
        return None;
    }

    let effective_epoch = line_epoch.or(banner_epoch);
    let mut metrics = Vec::with_capacity(raw_pairs.len());
    for (name, parsed) in raw_pairs {
        metrics.push(build_metric(name, line_step, effective_epoch, parsed));
    }

    Some((metrics, line_epoch))
}

fn parse_fairseq_coord_int(token: &str) -> Option<i64> {
    let trimmed = token.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<i64>().ok()
}

fn is_known_fairseq_metric_key(key: &str) -> bool {
    matches!(
        key,
        "loss"
            | "nll_loss"
            | "ppl"
            | "accuracy"
            | "acc"
            | "bleu"
            | "wer"
            | "cer"
            | "f1"
            | "rouge"
            | "gnorm"
            | "grad_norm"
            | "lr"
            | "wps"
            | "ups"
            | "wpb"
            | "bsz"
            | "clip"
            | "best_loss"
            | "best_bleu"
            | "best_accuracy"
            | "val_loss"
            | "train_loss"
            | "eval_loss"
    )
}

fn looks_like_fairseq_pipe_cells(cells: &[&str]) -> bool {
    let mut has_coord = false;
    let mut metric_count = 0usize;
    let mut key_buf = [0u8; 64];

    for &seg in cells {
        if seg.is_empty() || seg.contains(':') || seg.contains('=') {
            continue;
        }
        let mut tokens = seg.split_ascii_whitespace();
        let Some(raw_key) = tokens.next() else {
            continue;
        };
        let Some(raw_val) = tokens.next() else {
            continue;
        };
        if tokens.next().is_some() || raw_key.len() < 2 || raw_key.len() > 64 {
            continue;
        }
        let key_lower = lowercase_ascii_into(raw_key.as_bytes(), &mut key_buf);
        if key_lower == "epoch" || key_lower == "step" || key_lower == "num_updates" {
            if parse_fairseq_coord_int(raw_val).is_some() {
                has_coord = true;
            }
        } else if is_known_fairseq_metric_key(key_lower) && parse_metric_value(raw_val).is_some() {
            metric_count += 1;
        }
    }

    metric_count >= 2 || (has_coord && metric_count >= 1)
}

fn split_single_pipe_kv(seg: &str) -> Option<(&str, &str)> {
    if seg.contains("://") {
        return None;
    }
    let bytes = seg.as_bytes();
    let mut sep_idx: Option<usize> = None;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b':' || b == b'=' {
            if sep_idx.is_some() {
                return None;
            }
            sep_idx = Some(idx);
        }
    }
    let idx = sep_idx?;
    let lhs = seg[..idx].trim();
    let rhs = seg[idx + 1..].trim();
    if lhs.is_empty() || rhs.is_empty() {
        return None;
    }
    Some((lhs, rhs))
}

fn is_multi_word_pipe_key(lhs: &str) -> bool {
    let word_count = lhs.split_ascii_whitespace().count();
    (2..=5).contains(&word_count)
}

fn is_space_multiword_ml_qualifier_lead(word: &str) -> bool {
    matches!(
        word,
        "train"
            | "training"
            | "val"
            | "valid"
            | "validation"
            | "eval"
            | "evaluation"
            | "test"
            | "dev"
            | "total"
            | "avg"
            | "average"
            | "mean"
            | "min"
            | "max"
            | "best"
            | "last"
            | "curr"
            | "current"
            | "running"
            | "epoch"
            | "step"
            | "batch"
            | "grad"
            | "gradient"
            | "policy"
            | "value"
            | "actor"
            | "critic"
            | "kl"
            | "ce"
            | "mse"
            | "mae"
            | "l1"
            | "l2"
            | "top1"
            | "top5"
            | "top"
            | "micro"
            | "macro"
            | "weighted"
            | "recon"
            | "reconstruction"
            | "gen"
            | "disc"
            | "cls"
            | "box"
            | "dfl"
            | "obj"
            | "seg"
            | "mask"
            | "aux"
            | "lm"
            | "mlm"
            | "nsp"
            | "ctc"
            | "iou"
            | "miou"
            | "dice"
            | "fid"
            | "psnr"
            | "ssim"
            | "lpips"
            | "char"
            | "word"
            | "token"
            | "seq"
            | "learning"
            | "lr"
            | "weight"
            | "ema"
            | "student"
            | "teacher"
            | "target"
            | "source"
            | "domain"
            | "contrastive"
            | "triplet"
            | "focal"
            | "smooth"
            | "distill"
            | "distillation"
            | "rank"
            | "global"
            | "local"
    )
}

fn try_extract_step_comma_multiword_line(
    line: &str,
    banner_epoch: Option<i64>,
) -> Option<Vec<ExtractedMetric>> {
    if !starts_with_ascii_ci(line.as_bytes(), b"step") {
        return None;
    }
    if line.contains(['|', '{', '}', '=']) || line.contains("://") {
        return None;
    }
    if is_system_error_kv_skip_line(line) || starts_with_error_class_prefix(line) {
        return None;
    }
    let (prefix, rest) = line.split_once(':')?;
    if rest.contains(':') {
        return None;
    }
    let prefix_tokens: Vec<&str> = prefix.split_ascii_whitespace().collect();
    if prefix_tokens.len() != 2 || !prefix_tokens[0].eq_ignore_ascii_case("step") {
        return None;
    }
    let step = parse_fairseq_coord_int(prefix_tokens[1])?;
    let mut metrics = Vec::new();
    for raw_seg in rest.split(',') {
        let seg = raw_seg.trim().trim_end_matches('.');
        if seg.is_empty() {
            continue;
        }
        let (name, parsed) = parse_pipe_space_multiword_metric(seg)?;
        metrics.push(build_metric(name, Some(step), banner_epoch, parsed));
    }
    if metrics.is_empty() {
        None
    } else {
        Some(metrics)
    }
}

fn parse_pipe_space_multiword_metric(seg: &str) -> Option<(String, ParsedValue)> {
    let mut tokens = [""; 4];
    let mut token_count = 0usize;
    for tok in seg.split_ascii_whitespace() {
        if token_count == tokens.len() {
            return None;
        }
        tokens[token_count] = tok;
        token_count += 1;
    }
    if !(3..=4).contains(&token_count) {
        return None;
    }
    let key_words = &tokens[..token_count - 1];
    let val_tok = tokens[token_count - 1];
    let first_lower = key_words[0].to_ascii_lowercase();
    if !is_space_multiword_ml_qualifier_lead(&first_lower)
        || is_labeled_unit_forbidden_lead(key_words[0])
        || is_multiword_forbidden_prose_lead(&first_lower)
    {
        return None;
    }
    let last_lower = key_words[key_words.len() - 1].to_ascii_lowercase();
    if !is_multiword_ml_head_token(&last_lower) {
        return None;
    }
    if key_words.len() == 3 {
        let middle_lower = key_words[1].to_ascii_lowercase();
        if !is_multiword_three_word_qualifier(&first_lower)
            || !is_space_multiword_ml_qualifier_lead(&middle_lower)
        {
            return None;
        }
    }
    let normalized = normalize_multiword_metric_name(key_words)?;
    if is_step_key(&normalized)
        || is_epoch_key(&normalized)
        || is_ignored_key(&normalized)
        || !is_valid_metric_key(&normalized)
    {
        return None;
    }
    let parsed = parse_pipe_kv_value(val_tok, None)
        .or_else(|| parse_metric_value(trim_value_punctuation(val_tok)))?;
    Some((normalized, parsed))
}

fn parse_pipe_coord(rhs: &str) -> Option<i64> {
    let trimmed = rhs.trim();
    if trimmed.is_empty() {
        return None;
    }
    let v_end = scan_value_token_end(trimmed.as_bytes(), 0);
    let token = trim_value_punctuation(&trimmed[..v_end]);
    parse_coord_token(token)
}

fn parse_pipe_kv_value(rhs: &str, default_unit: Option<&'static str>) -> Option<ParsedValue> {
    let trimmed = rhs.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parsed = parse_metric_value(trim_value_punctuation(trimmed))
        .or_else(|| {
            let bytes = trimmed.as_bytes();
            try_parse_kv_fraction_percent(trimmed, bytes, 0)
                .filter(|(_, end)| trimmed[*end..].trim().is_empty())
                .map(|(parsed_frac, _)| parsed_frac)
        })
        .or_else(|| {
            let bytes = trimmed.as_bytes();
            let v_end = scan_value_token_end(bytes, 0);
            if v_end == 0 {
                return None;
            }
            if let Some(pm_end) = try_extend_kv_pm_span(trimmed, bytes, 0, v_end) {
                let pm_raw = trim_value_punctuation(&trimmed[..pm_end]);
                if let Some(pm_parsed) = parse_metric_value(pm_raw) {
                    return Some(pm_parsed);
                }
            }
            let val_raw = trim_value_punctuation(&trimmed[..v_end]);
            let mut base_parsed = parse_metric_value(val_raw)?;
            if let ParsedValue::Finite { value, unit: None } = base_parsed
                && let Some((unit, _)) = try_consume_spaced_unit(trimmed, bytes, v_end)
            {
                base_parsed = ParsedValue::Finite {
                    value,
                    unit: Some(unit),
                };
            }
            Some(base_parsed)
        })?;
    Some(match parsed {
        ParsedValue::Finite { value, unit: None } if default_unit.is_some() => {
            ParsedValue::Finite {
                value,
                unit: default_unit,
            }
        }
        other => other,
    })
}

fn has_conflicting_same_name_uncoord(metrics: &[ExtractedMetric]) -> bool {
    if metrics.len() < 2 {
        return false;
    }
    for i in 0..metrics.len() {
        let left = &metrics[i];
        if left.step.is_some() || left.epoch.is_some() {
            continue;
        }
        for right in &metrics[i + 1..] {
            if right.step.is_some() || right.epoch.is_some() {
                continue;
            }
            if left.name == right.name
                && (left.value_f64.map(f64::to_bits) != right.value_f64.map(f64::to_bits)
                    || left.special_value != right.special_value
                    || left.unit != right.unit
                    || left.is_anomaly != right.is_anomaly)
            {
                return true;
            }
        }
    }
    false
}

fn push_deduped(
    metric: ExtractedMetric,
    results: &mut Vec<ExtractedMetric>,
    seen_coord_metrics: &mut HashSet<MetricDedupKey>,
    last_uncoord_by_name: &mut HashMap<String, MetricDedupKey>,
) {
    if metric.step.is_some() || metric.epoch.is_some() {
        let key = MetricDedupKey::from_metric(&metric);
        if seen_coord_metrics.insert(key) {
            results.push(metric);
        }
        return;
    }

    if let Some(prev) = last_uncoord_by_name.get_mut(metric.name.as_str()) {
        if prev.matches_uncoord(&metric) {
            return;
        }
        prev.update_uncoord(&metric);
        results.push(metric);
    } else {
        let key = MetricDedupKey::from_metric(&metric);
        last_uncoord_by_name.insert(metric.name.clone(), key);
        results.push(metric);
    }
}

fn build_metric(
    name: String,
    step: Option<i64>,
    epoch: Option<i64>,
    parsed: ParsedValue,
) -> ExtractedMetric {
    match parsed {
        ParsedValue::Finite { value, unit } => {
            let is_anomaly = is_exploding_metric(&name, value);
            ExtractedMetric::from_f64(
                name,
                step,
                epoch,
                value,
                unit.map(str::to_owned),
                is_anomaly,
            )
        }
        ParsedValue::Special(special) => ExtractedMetric {
            name,
            step,
            epoch,
            value_f64: None,
            special_value: Some(special),
            unit: None,
            is_anomaly: true,
        },
    }
}

fn is_exploding_metric(name: &str, value: f64) -> bool {
    if !value.is_finite() {
        return true;
    }
    (name.contains("loss") || name.contains("grad_norm")) && value.abs() >= LOSS_EXPLOSION_THRESHOLD
}

enum ActiveTableState {
    Horizontal(Vec<TableHeaderCol>),
    VerticalKv,
    HierarchicalKv {
        section: String,
    },
    TaskMetricValue {
        col_count: usize,
        task_col: usize,
        metric_col: usize,
        value_col: usize,
        last_task: Option<String>,
    },
    Ignored {
        cols: usize,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TableBorderKind {
    OpenOrMiddle,
    ClosingBottom,
}

struct TableHeaderCol {
    name: String,
    default_unit: Option<&'static str>,
}

fn classify_table_border_line(line: &str, feats: &LineFeatures) -> Option<TableBorderKind> {
    if feats.has_plus && is_ascii_table_border_line(line) {
        return Some(TableBorderKind::OpenOrMiddle);
    }
    if feats.has_box_drawing {
        return classify_unicode_table_border_line(line);
    }
    None
}

fn is_ascii_table_border_line(line: &str) -> bool {
    let bytes = line.as_bytes();
    if bytes.len() < 3 || bytes[0] != b'+' || bytes[bytes.len() - 1] != b'+' {
        return false;
    }
    let mut plus_count = 0usize;
    let mut has_dash = false;
    for &b in bytes {
        match b {
            b'+' => plus_count += 1,
            b'-' | b'=' => has_dash = true,
            b':' | b' ' | b'\t' => {}
            _ => return false,
        }
    }
    plus_count >= 2 && has_dash
}

fn classify_unicode_table_border_line(line: &str) -> Option<TableBorderKind> {
    let mut has_horizontal = false;
    let mut first_char: Option<char> = None;
    let mut last_char: Option<char> = None;
    let mut has_bottom_junction = false;
    let mut has_non_bottom_junction = false;

    for ch in line.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if !('\u{2500}'..='\u{257F}').contains(&ch) {
            return None;
        }
        if first_char.is_none() {
            first_char = Some(ch);
        }
        last_char = Some(ch);
        match ch {
            '─' | '━' | '═' | '┄' | '┅' | '┈' | '┉' | '╌' | '╍' => {
                has_horizontal = true
            }
            '└' | '┕' | '┖' | '┗' | '┘' | '┙' | '┚' | '┛' | '╘' | '╙' | '╚' | '╛' | '╜' | '╝'
            | '╰' | '╯' | '┴' | '┵' | '┶' | '┷' | '┸' | '┹' | '┺' | '┻' | '╧' | '╨' | '╩' =>
            {
                has_bottom_junction = true;
            }
            '┌' | '┍' | '┎' | '┏' | '┐' | '┑' | '┒' | '┓' | '╒' | '╓' | '╔' | '╕' | '╖' | '╗'
            | '╭' | '╮' | '┬' | '┭' | '┮' | '┯' | '┰' | '┱' | '┲' | '┳' | '╤' | '╥' | '╦' | '├'
            | '┝' | '┞' | '┟' | '┠' | '┡' | '┢' | '┣' | '┤' | '┥' | '┦' | '┧' | '┨' | '┩' | '┪'
            | '┫' | '┼' | '┽' | '┾' | '┿' | '╀' | '╁' | '╂' | '╃' | '╄' | '╅' | '╆' | '╇' | '╈'
            | '╉' | '╊' | '╋' | '╞' | '╟' | '╠' | '╡' | '╢' | '╣' | '╪' | '╫' | '╬' =>
            {
                has_non_bottom_junction = true;
            }
            _ => {}
        }
    }

    if !has_horizontal {
        return None;
    }

    let is_closing = has_bottom_junction
        && !has_non_bottom_junction
        && matches!(
            first_char,
            Some('└' | '┕' | '┖' | '┗' | '╘' | '╙' | '╚' | '╰' | '─' | '━' | '═')
        )
        && matches!(
            last_char,
            Some('┘' | '┙' | '┚' | '┛' | '╛' | '╜' | '╝' | '╯' | '─' | '━' | '═')
        );

    if is_closing {
        Some(TableBorderKind::ClosingBottom)
    } else {
        Some(TableBorderKind::OpenOrMiddle)
    }
}

fn try_parse_table_line(
    line: &str,
    active_table: &mut Option<ActiveTableState>,
    banner_epoch: Option<i64>,
) -> Option<Vec<ExtractedMetric>> {
    let cells = split_table_cells(line);
    if cells.len() < 2 {
        if cells.len() == 1 && cells[0].contains('+') && is_separator_cell(cells[0]) {
            return Some(Vec::new());
        }
        return None;
    }

    if cells.iter().all(|cell| is_separator_cell(cell)) {
        return Some(Vec::new());
    }

    if let Some(ActiveTableState::TaskMetricValue {
        col_count,
        task_col,
        metric_col,
        value_col,
        last_task,
    }) = active_table.as_mut()
        && cells.len() == *col_count
    {
        if let Some(ActiveTableState::TaskMetricValue {
            col_count: new_col_count,
            task_col: new_task_col,
            metric_col: new_metric_col,
            value_col: new_value_col,
            last_task: new_last_task,
        }) = try_parse_task_metric_value_header(&cells)
        {
            *col_count = new_col_count;
            *task_col = new_task_col;
            *metric_col = new_metric_col;
            *value_col = new_value_col;
            *last_task = new_last_task;
            return Some(Vec::new());
        }

        let raw_task_cell = cells[*task_col].trim();
        let raw_task = raw_task_cell
            .strip_prefix("- ")
            .map(str::trim)
            .unwrap_or(raw_task_cell);
        let task_for_row = if !raw_task.is_empty() {
            let normalized = normalize_table_header(raw_task);
            if normalized
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphabetic)
            {
                *last_task = Some(normalized);
                last_task.as_deref()
            } else {
                None
            }
        } else {
            last_task.as_deref()
        };

        let raw_metric_base = cells[*metric_col]
            .trim()
            .split(',')
            .next()
            .unwrap_or_default()
            .trim();
        let metric = normalize_table_header(raw_metric_base);

        let mut out = Vec::new();
        if let Some(task) = task_for_row
            && !task.is_empty()
            && !metric.is_empty()
            && !is_ignored_key(&metric)
            && let Some(val) = parse_metric_value(cells[*value_col])
        {
            let full_name = format!("{task}/{metric}");
            if is_valid_metric_key(&full_name) {
                out.push(build_metric(full_name, None, banner_epoch, val));
            }
        }
        return Some(out);
    }

    if let Some(ActiveTableState::HierarchicalKv { section }) = active_table.as_mut()
        && cells.len() == 2
    {
        if let Some(next_section) = parse_hierarchical_section_row(&cells) {
            *section = next_section;
            return Some(Vec::new());
        }
        if let Some(val) = parse_metric_value(cells[1]) {
            let mut out = Vec::new();
            let key_lower = cells[0].to_ascii_lowercase();
            if is_valid_metric_key(&key_lower) {
                let full_name = format!("{section}{key_lower}");
                if !is_ignored_key(&full_name) && is_valid_metric_key(&full_name) {
                    out.push(build_metric(full_name, None, banner_epoch, val));
                }
            }
            return Some(out);
        }
        if is_vertical_kv_table_header(&cells) {
            *active_table = Some(ActiveTableState::VerticalKv);
            return Some(Vec::new());
        }
        if is_non_metric_2col_header(&cells) {
            *active_table = Some(ActiveTableState::Ignored { cols: 2 });
            return Some(Vec::new());
        }
        if let Some(headers) = parse_table_header_row(&cells)
            && headers
                .iter()
                .any(|h| is_step_key(&h.name) || is_epoch_key(&h.name))
        {
            *active_table = Some(ActiveTableState::Horizontal(headers));
            return Some(Vec::new());
        }
        return Some(Vec::new());
    }

    match active_table.as_ref() {
        Some(ActiveTableState::Ignored { cols }) if cells.len() == *cols => {
            return Some(Vec::new());
        }
        Some(ActiveTableState::VerticalKv) if cells.len() == 2 => {
            if let Some(val) = parse_metric_value(cells[1]) {
                let mut out = Vec::new();
                if let Some(col) = parse_table_header_cell(cells[0])
                    && !is_step_key(&col.name)
                    && !is_epoch_key(&col.name)
                    && !is_ignored_key(&col.name)
                {
                    let adjusted = match val {
                        ParsedValue::Finite { value, unit: None } if col.default_unit.is_some() => {
                            ParsedValue::Finite {
                                value,
                                unit: col.default_unit,
                            }
                        }
                        other => other,
                    };
                    out.push(build_metric(col.name, None, banner_epoch, adjusted));
                }
                return Some(out);
            }
            if is_vertical_kv_table_header(&cells) {
                return Some(Vec::new());
            }
            if is_non_metric_2col_header(&cells) {
                *active_table = Some(ActiveTableState::Ignored { cols: 2 });
                return Some(Vec::new());
            }
            if let Some(headers) = parse_table_header_row(&cells)
                && headers
                    .iter()
                    .any(|h| is_step_key(&h.name) || is_epoch_key(&h.name))
            {
                *active_table = Some(ActiveTableState::Horizontal(headers));
                return Some(Vec::new());
            }
            return Some(Vec::new());
        }
        Some(ActiveTableState::Horizontal(headers)) if cells.len() == headers.len() => {
            let mut parsed_cells: Vec<Option<ParsedValue>> = Vec::with_capacity(cells.len());
            let mut any_numeric = false;
            for cell in &cells {
                let parsed = parse_metric_value(cell);
                if parsed.is_some() {
                    any_numeric = true;
                }
                parsed_cells.push(parsed);
            }

            if any_numeric {
                let mut row_step: Option<i64> = None;
                let mut row_epoch: Option<i64> = None;
                let mut has_epoch_col = false;

                for (header, parsed) in headers.iter().zip(parsed_cells.iter()) {
                    if is_step_key(&header.name) {
                        if let Some(ParsedValue::Finite { value, unit: None }) = parsed {
                            row_step = float_to_coord(*value);
                        }
                    } else if is_epoch_key(&header.name) {
                        has_epoch_col = true;
                        if let Some(ParsedValue::Finite { value, unit: None }) = parsed {
                            row_epoch = float_to_coord(*value);
                        }
                    }
                }

                if !has_epoch_col {
                    row_epoch = banner_epoch;
                }

                let row_label = if headers.len() >= 2
                    && is_row_label_table_header(&headers[0].name)
                    && parsed_cells[0].is_none()
                {
                    let normalized = normalize_table_header(cells[0].trim());
                    if !normalized.is_empty()
                        && normalized
                            .as_bytes()
                            .first()
                            .is_some_and(u8::is_ascii_alphabetic)
                        && normalized.bytes().all(is_key_char)
                    {
                        Some(normalized)
                    } else {
                        None
                    }
                } else {
                    None
                };

                let mut out = Vec::new();
                for (col_idx, (header, parsed)) in headers.iter().zip(parsed_cells).enumerate() {
                    if row_label.is_some() && col_idx == 0 {
                        continue;
                    }
                    if is_step_key(&header.name)
                        || is_epoch_key(&header.name)
                        || is_ignored_key(&header.name)
                    {
                        continue;
                    }
                    if let Some(val) = parsed {
                        let metric_name = if let Some(prefix) = row_label.as_deref() {
                            let prefixed = format!("{prefix}/{}", header.name);
                            if !is_valid_metric_key(&prefixed) {
                                continue;
                            }
                            prefixed
                        } else {
                            header.name.clone()
                        };
                        let adjusted = match val {
                            ParsedValue::Finite { value, unit: None }
                                if header.default_unit.is_some() =>
                            {
                                ParsedValue::Finite {
                                    value,
                                    unit: header.default_unit,
                                }
                            }
                            other => other,
                        };
                        out.push(build_metric(metric_name, row_step, row_epoch, adjusted));
                    }
                }
                return Some(out);
            }
        }
        _ => {}
    }

    if let Some(section) = parse_hierarchical_section_row(&cells) {
        *active_table = Some(ActiveTableState::HierarchicalKv { section });
        return Some(Vec::new());
    }

    if is_vertical_kv_table_header(&cells) {
        *active_table = Some(ActiveTableState::VerticalKv);
        return Some(Vec::new());
    }

    if is_non_metric_2col_header(&cells) {
        *active_table = Some(ActiveTableState::Ignored { cols: cells.len() });
        return Some(Vec::new());
    }

    if let Some(task_table) = try_parse_task_metric_value_header(&cells) {
        *active_table = Some(task_table);
        return Some(Vec::new());
    }

    let starts_with_table_bar = line.trim().chars().next().is_some_and(is_table_bar_char);
    if !starts_with_table_bar && looks_like_fairseq_pipe_cells(&cells) {
        return None;
    }

    if let Some(headers) = parse_table_header_row(&cells) {
        *active_table = Some(ActiveTableState::Horizontal(headers));
        return Some(Vec::new());
    }

    None
}

fn parse_hierarchical_section_row(cells: &[&str]) -> Option<String> {
    if cells.len() != 2 || !cells[1].is_empty() {
        return None;
    }
    let prefix = cells[0].strip_suffix('/')?;
    if prefix.is_empty() || prefix.len() > 32 {
        return None;
    }
    let mut seg_count = 0usize;
    for seg in prefix.split('/') {
        seg_count += 1;
        if seg.is_empty() || seg_count > 2 {
            return None;
        }
        let bytes = seg.as_bytes();
        if !bytes[0].is_ascii_alphabetic() || !bytes[bytes.len() - 1].is_ascii_alphanumeric() {
            return None;
        }
        if !bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            return None;
        }
    }
    Some(format!("{}/", prefix.to_ascii_lowercase()))
}

#[inline]
fn is_table_bar_char(ch: char) -> bool {
    matches!(ch, '|' | '│' | '┃' | '║')
}

fn split_table_cells(line: &str) -> Vec<&str> {
    let mut slice = line.trim();
    if let Some(first) = slice.chars().next()
        && is_table_bar_char(first)
    {
        slice = &slice[first.len_utf8()..];
    }
    if let Some(last) = slice.chars().next_back()
        && is_table_bar_char(last)
    {
        slice = &slice[..slice.len() - last.len_utf8()];
    }
    slice.split(is_table_bar_char).map(str::trim).collect()
}

fn is_separator_cell(cell: &str) -> bool {
    if cell.is_empty() {
        return false;
    }
    let mut has_dash = false;
    for ch in cell.chars() {
        match ch {
            '-' | '=' | '─' | '━' | '═' | '┄' | '┅' | '┈' | '┉' | '╌' | '╍' => {
                has_dash = true
            }
            ':' | '+' | ' ' | '\t' => {}
            c if ('\u{2500}'..='\u{257F}').contains(&c) => {}
            _ => return false,
        }
    }
    has_dash
}

fn normalize_header_label(cell: &str) -> String {
    let mut out = String::with_capacity(cell.len());
    let mut prev_space = false;
    for ch in cell.trim().chars() {
        if ch.is_ascii_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        }
    }
    out
}

fn is_vertical_kv_table_header(cells: &[&str]) -> bool {
    if cells.len() != 2 || parse_metric_value(cells[1]).is_some() {
        return false;
    }
    let c0 = normalize_header_label(cells[0]);
    let c1 = normalize_header_label(cells[1]);
    let left_ok = matches!(
        c0.as_str(),
        "metric"
            | "metrics"
            | "test metric"
            | "test_metric"
            | "val metric"
            | "val_metric"
            | "validate metric"
            | "validate_metric"
            | "validation metric"
            | "validation_metric"
            | "train metric"
            | "train_metric"
            | "eval metric"
            | "eval_metric"
            | "metric name"
            | "metric_name"
    );
    if !left_ok {
        return false;
    }
    matches!(
        c1.as_str(),
        "value"
            | "values"
            | "score"
            | "scores"
            | "result"
            | "results"
            | "mean"
            | "avg"
            | "test"
            | "val"
            | "eval"
    ) || c1.starts_with("dataloader")
        || c1.starts_with("run ")
        || c1.starts_with("seed ")
        || c1.starts_with("split ")
}

fn is_non_metric_2col_header(cells: &[&str]) -> bool {
    if cells.len() != 2 {
        return false;
    }
    let c0 = normalize_header_label(cells[0]);
    let c1 = normalize_header_label(cells[1]);
    let left_is_non_metric = matches!(
        c0.as_str(),
        "config"
            | "configuration"
            | "hyperparameter"
            | "hyperparameters"
            | "hparam"
            | "hparams"
            | "param"
            | "params"
            | "parameter"
            | "parameters"
            | "arg"
            | "args"
            | "argument"
            | "arguments"
            | "option"
            | "options"
            | "setting"
            | "settings"
            | "field"
            | "fields"
            | "key"
            | "keys"
            | "flag"
            | "flags"
            | "layer"
            | "layers"
            | "module"
            | "modules"
            | "component"
            | "components"
            | "property"
            | "properties"
            | "attribute"
            | "attributes"
            | "env"
            | "variable"
            | "variables"
    );
    let right_is_generic = matches!(
        c1.as_str(),
        "value"
            | "values"
            | "default"
            | "defaults"
            | "setting"
            | "settings"
            | "config"
            | "type"
            | "dtype"
            | "shape"
            | "output shape"
            | "param"
            | "params"
            | "parameter"
            | "parameters"
            | "trainable"
            | "description"
            | "desc"
            | "info"
    );
    left_is_non_metric || right_is_generic
}

fn try_parse_task_metric_value_header(cells: &[&str]) -> Option<ActiveTableState> {
    if cells.len() < 3 {
        return None;
    }

    let mut task_col: Option<usize> = None;
    let mut metric_col: Option<usize> = None;
    let mut value_col: Option<usize> = None;

    for (idx, &cell) in cells.iter().enumerate() {
        let label = normalize_header_label(cell);
        match label.as_str() {
            "task" | "tasks" => {
                if task_col.is_some() {
                    return None;
                }
                task_col = Some(idx);
            }
            "metric" | "metrics" => {
                if metric_col.is_some() {
                    return None;
                }
                metric_col = Some(idx);
            }
            "value" | "score" => {
                if value_col.is_some() {
                    return None;
                }
                value_col = Some(idx);
            }
            _ => {
                if !is_valid_task_table_other_header(cell) {
                    return None;
                }
            }
        }
    }

    Some(ActiveTableState::TaskMetricValue {
        col_count: cells.len(),
        task_col: task_col?,
        metric_col: metric_col?,
        value_col: value_col?,
        last_task: None,
    })
}

fn is_valid_task_table_other_header(cell: &str) -> bool {
    let trimmed = cell.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.len() > 32
        || trimmed.contains('=')
        || trimmed.contains(':')
        || parse_metric_value(trimmed).is_some()
    {
        return false;
    }
    is_valid_header_base(trimmed) || parse_table_header_cell(trimmed).is_some()
}

fn parse_table_header_row(cells: &[&str]) -> Option<Vec<TableHeaderCol>> {
    if cells.len() < 2 {
        return None;
    }
    let mut cols = Vec::with_capacity(cells.len());
    for &cell in cells {
        cols.push(parse_table_header_cell(cell)?);
    }
    Some(cols)
}

fn parse_table_header_cell(cell: &str) -> Option<TableHeaderCol> {
    let trimmed = cell.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return None;
    }
    if trimmed.contains('=') || trimmed.contains(':') || parse_metric_value(trimmed).is_some() {
        return None;
    }

    let (name, default_unit) = if let Some(without_close) = trimmed.strip_suffix(')') {
        let open_pos = without_close.find('(')?;
        let base = without_close[..open_pos].trim();
        let inner = without_close[open_pos + 1..].trim();
        if base.is_empty()
            || inner.is_empty()
            || base.contains(')')
            || inner.contains('(')
            || inner.contains(')')
            || !is_valid_header_base(base)
        {
            return None;
        }
        if let Some(unit) = parse_unit_suffix(inner) {
            (normalize_table_header(base), Some(unit))
        } else if is_valid_header_qualifier(inner) {
            let base_norm = normalize_table_header(base);
            let qual_norm = normalize_table_header(inner);
            (format!("{base_norm}_{qual_norm}"), None)
        } else {
            return None;
        }
    } else if let Some(pct_prefix) = trimmed.strip_suffix('%') {
        if pct_prefix.contains(['(', ')'])
            || !is_valid_pct_header_prefix(pct_prefix)
            || !is_valid_header_base(pct_prefix)
        {
            return None;
        }
        let base_norm = normalize_table_header(pct_prefix);
        (format!("{base_norm}_pct"), Some("%"))
    } else {
        if trimmed.contains('(') || trimmed.contains(')') || !is_valid_header_base(trimmed) {
            return None;
        }
        (normalize_table_header(trimmed), None)
    };

    if name.len() > 64 {
        return None;
    }
    if !is_step_key(&name) && !is_epoch_key(&name) && !is_valid_metric_key(&name) {
        return None;
    }
    Some(TableHeaderCol { name, default_unit })
}

fn is_valid_pct_header_prefix(prefix: &str) -> bool {
    let bytes = prefix.as_bytes();
    bytes.len() >= 2
        && bytes.len() <= 60
        && bytes[0].is_ascii_alphabetic()
        && bytes[bytes.len() - 1].is_ascii_alphanumeric()
}

fn is_valid_header_base(text: &str) -> bool {
    if text.is_empty() || text.contains('=') || text.contains(':') {
        return false;
    }
    if parse_metric_value(text).is_some() {
        return false;
    }
    if !text.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) {
        return false;
    }
    text.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/' | b'@' | b' '))
}

fn is_valid_header_qualifier(inner: &str) -> bool {
    let bytes = inner.as_bytes();
    if bytes.is_empty() || bytes.len() > 16 {
        return false;
    }
    if !bytes[0].is_ascii_alphanumeric() || !bytes[bytes.len() - 1].is_ascii_alphanumeric() {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b' '))
}

fn is_row_label_table_header(name: &str) -> bool {
    matches!(
        name,
        "task"
            | "tasks"
            | "dataset"
            | "benchmark"
            | "model"
            | "split"
            | "subset"
            | "method"
            | "class"
            | "category"
            | "language"
            | "lang"
    )
}

fn normalize_table_header(cell: &str) -> String {
    let mut out = String::with_capacity(cell.len());
    let mut prev_sep = false;
    for ch in cell.trim().chars() {
        if ch.is_ascii_whitespace() {
            if !prev_sep && !out.is_empty() {
                out.push('_');
                prev_sep = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        }
    }
    out
}

fn try_parse_csv_line(
    trimmed: &str,
    active_csv_headers: &mut Option<Vec<TableHeaderCol>>,
    banner_epoch: Option<i64>,
) -> Option<Vec<ExtractedMetric>> {
    if !trimmed.contains(',') || trimmed.contains(['=', ':', '|', '{', '}']) {
        *active_csv_headers = None;
        return None;
    }

    let cells: Vec<&str> = trimmed.split(',').map(str::trim).collect();
    if cells.len() < 2 {
        *active_csv_headers = None;
        return None;
    }

    if let Some(headers) = active_csv_headers.as_ref()
        && cells.len() == headers.len()
    {
        let mut parsed_cells = Vec::with_capacity(cells.len());
        let mut all_valid = true;
        for &cell in &cells {
            if let Some(val) = parse_metric_value(cell) {
                parsed_cells.push(val);
            } else {
                all_valid = false;
                break;
            }
        }

        if all_valid {
            let mut row_step: Option<i64> = None;
            let mut row_epoch: Option<i64> = None;
            let mut has_epoch_col = false;

            for (header, parsed) in headers.iter().zip(parsed_cells.iter()) {
                if is_step_key(&header.name) {
                    if let ParsedValue::Finite { value, unit: None } = parsed {
                        row_step = float_to_coord(*value);
                    }
                } else if is_epoch_key(&header.name) {
                    has_epoch_col = true;
                    if let ParsedValue::Finite { value, unit: None } = parsed {
                        row_epoch = float_to_coord(*value);
                    }
                }
            }

            if !has_epoch_col {
                row_epoch = banner_epoch;
            }

            let mut out = Vec::with_capacity(headers.len());
            for (header, parsed) in headers.iter().zip(parsed_cells) {
                if is_step_key(&header.name)
                    || is_epoch_key(&header.name)
                    || is_ignored_key(&header.name)
                {
                    continue;
                }
                let adjusted = match parsed {
                    ParsedValue::Finite { value, unit: None } if header.default_unit.is_some() => {
                        ParsedValue::Finite {
                            value,
                            unit: header.default_unit,
                        }
                    }
                    other => other,
                };
                out.push(build_metric(
                    header.name.clone(),
                    row_step,
                    row_epoch,
                    adjusted,
                ));
            }
            return Some(out);
        }
    }

    if let Some(headers) = parse_strict_csv_header_row(&cells) {
        *active_csv_headers = Some(headers);
        return Some(Vec::new());
    }

    *active_csv_headers = None;
    None
}

fn parse_strict_csv_header_row(cells: &[&str]) -> Option<Vec<TableHeaderCol>> {
    if cells.len() < 2 || cells.len() > 24 {
        return None;
    }

    let mut headers = Vec::with_capacity(cells.len());
    for &cell in cells {
        if !is_strict_csv_header_cell(cell) {
            return None;
        }
        headers.push(parse_table_header_cell(cell)?);
    }

    let has_metric_col = headers
        .iter()
        .any(|h| !is_step_key(&h.name) && !is_epoch_key(&h.name) && !is_ignored_key(&h.name));
    let has_coord_or_ml_metric_col = headers
        .iter()
        .any(|h| is_step_key(&h.name) || is_epoch_key(&h.name) || is_known_csv_ml_metric(&h.name));

    if has_metric_col && has_coord_or_ml_metric_col {
        Some(headers)
    } else {
        None
    }
}

fn is_strict_csv_header_cell(cell: &str) -> bool {
    let trimmed = cell.trim();
    if trimmed.is_empty() || !trimmed.as_bytes()[0].is_ascii_alphabetic() {
        return false;
    }
    if let Some(without_close) = trimmed.strip_suffix(')') {
        let Some(open_pos) = without_close.find('(') else {
            return false;
        };
        let base = without_close[..open_pos].trim_end_matches([' ', '\t']);
        let inner = without_close[open_pos + 1..].trim();
        !base.is_empty()
            && !base.bytes().any(|b| b.is_ascii_whitespace())
            && parse_unit_suffix(inner).is_some()
    } else {
        !trimmed.bytes().any(|b| b.is_ascii_whitespace())
    }
}

fn is_known_csv_ml_metric(name: &str) -> bool {
    name.contains(['_', '/', '@'])
        || matches!(
            name,
            "loss"
                | "acc"
                | "accuracy"
                | "f1"
                | "lr"
                | "bleu"
                | "psnr"
                | "auc"
                | "mae"
                | "rmse"
                | "ppl"
                | "perplexity"
                | "precision"
                | "recall"
                | "ssim"
                | "iou"
                | "miou"
                | "map"
                | "mse"
                | "wer"
                | "cer"
                | "rouge"
        )
}

#[derive(Clone, Copy, Default)]
struct BracketedCoords {
    epoch: Option<i64>,
    step: Option<i64>,
    skip_kv_span: Option<(usize, usize)>,
}

fn try_extract_average_meter_line(
    line: &str,
    banner_epoch: Option<i64>,
    has_percent: bool,
    has_lbracket: bool,
) -> Option<(Vec<ExtractedMetric>, Option<i64>)> {
    if is_system_error_kv_skip_line(line)
        || starts_with_error_class_prefix(line)
        || (has_percent && is_incomplete_progress_bar_line(line))
    {
        return None;
    }

    let bracket_coords = if has_lbracket {
        parse_bracketed_coords(line)
    } else {
        BracketedCoords::default()
    };
    let mut line_epoch = bracket_coords.epoch;
    let mut line_step = extract_bare_coord(line, b"step").or(bracket_coords.step);
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut raw_pairs: Vec<(String, ParsedValue)> = Vec::new();
    let mut key_buf = [0u8; 64];
    let mut i = 0;

    while i < n {
        if let Some((skip_start, skip_end)) = bracket_coords.skip_kv_span
            && i >= skip_start
            && i < skip_end
        {
            i = skip_end;
            continue;
        }
        let b = bytes[i];
        if b.is_ascii_alphabetic() && is_key_boundary(bytes, i) {
            let key_start = i;
            let mut k_end = i;
            while k_end < n && is_key_char(bytes[k_end]) {
                k_end += 1;
            }
            let key_len = k_end - key_start;

            if (2..=64).contains(&key_len) && k_end < n && matches!(bytes[k_end], b' ' | b'\t') {
                let v_start = skip_ascii_hspaces(bytes, k_end);
                if v_start < n && bytes[v_start] != b'=' && bytes[v_start] != b':' {
                    let v_end = scan_average_meter_val_end(bytes, v_start);
                    let val_raw = line[v_start..v_end].trim_end_matches([',', ';']);
                    if let Some(parsed_val) = parse_metric_value(val_raw) {
                        let p_start = skip_ascii_hspaces(bytes, v_end);
                        if p_start < n
                            && bytes[p_start] == b'('
                            && let Some(close_rel) = line[p_start + 1..].find(')')
                        {
                            let avg_raw = line[p_start + 1..p_start + 1 + close_rel].trim();
                            if !avg_raw.is_empty() && parse_metric_value(avg_raw).is_some() {
                                let key_lower =
                                    lowercase_ascii_into(&bytes[key_start..k_end], &mut key_buf);
                                if !is_step_key(key_lower)
                                    && !is_epoch_key(key_lower)
                                    && !is_ignored_key(key_lower)
                                    && is_valid_metric_key(key_lower)
                                {
                                    raw_pairs.push((key_lower.to_owned(), parsed_val));
                                }
                                i = p_start + 1 + close_rel + 1;
                                continue;
                            }
                        }
                    }
                }
            }
            i = k_end;
            continue;
        }
        i += 1;
    }

    if raw_pairs.is_empty() {
        return None;
    }

    if line_epoch.is_none() {
        line_epoch = extract_bare_coord(line, b"epoch");
    }
    if line_step.is_none() {
        line_step = extract_bare_coord(line, b"step");
    }

    let effective_epoch = line_epoch.or(banner_epoch);
    let mut metrics = Vec::with_capacity(raw_pairs.len());
    for (name, parsed) in raw_pairs {
        metrics.push(build_metric(name, line_step, effective_epoch, parsed));
    }

    Some((metrics, line_epoch))
}

fn parse_bracketed_coords(line: &str) -> BracketedCoords {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut line_epoch: Option<i64> = None;
    let mut line_step: Option<i64> = None;
    let mut skip_kv_span: Option<(usize, usize)> = None;
    let mut i = 0;

    while i < n {
        let b = bytes[i];
        if matches!(b, b'e' | b'E' | b't' | b'T' | b'v' | b'V')
            && (i == 0 || !is_key_char(bytes[i - 1]))
        {
            let rest = &bytes[i..];
            if starts_with_ascii_ci(rest, b"epoch") && (i + 5 == n || !is_key_char(bytes[i + 5])) {
                let after_stage = skip_optional_epoch_stage(bytes, i + 5);
                let j = skip_coord_label_sep(bytes, after_stage);
                if let Some((ep, after_ep)) = parse_bracket_coord(bytes, j, false) {
                    line_epoch = Some(ep);
                    let k = skip_ascii_hspaces(bytes, after_ep);
                    if let Some((st, after_st)) = parse_bracket_coord(bytes, k, false) {
                        line_step = Some(st);
                        i = after_st;
                        continue;
                    }
                    i = after_ep;
                    continue;
                }
                if let Some((ep, after_ep)) = parse_plain_coord(bytes, j) {
                    let k = skip_ascii_hspaces(bytes, after_ep);
                    if let Some((st, after_st)) = parse_bracket_coord(bytes, k, true) {
                        line_epoch = Some(ep);
                        if line_step.is_none() {
                            line_step = Some(st);
                        }
                        i = after_st;
                        continue;
                    }
                }
            } else if starts_with_ascii_ci(rest, b"train")
                && (i + 5 == n || !is_key_char(bytes[i + 5]))
            {
                let j = skip_coord_label_sep(bytes, i + 5);
                if let Some((ep, after_ep)) = parse_plain_coord(bytes, j) {
                    let k = skip_ascii_hspaces(bytes, after_ep);
                    if let Some((st, after_st)) = parse_bracket_coord(bytes, k, true) {
                        line_epoch = Some(ep);
                        line_step = Some(st);
                        skip_kv_span = Some((i, after_st));
                        i = after_st;
                        continue;
                    }
                }
                if line_step.is_none()
                    && let Some((st, after_st)) = parse_bracket_coord(bytes, j, true)
                {
                    line_step = Some(st);
                    i = after_st;
                    continue;
                }
            } else if line_step.is_none() {
                let matched_len = if (starts_with_ascii_ci(rest, b"test")
                    || starts_with_ascii_ci(rest, b"eval"))
                    && (i + 4 == n || !is_key_char(bytes[i + 4]))
                {
                    Some(4)
                } else if starts_with_ascii_ci(rest, b"val")
                    && (i + 3 == n || !is_key_char(bytes[i + 3]))
                {
                    Some(3)
                } else {
                    None
                };

                if let Some(kw_len) = matched_len {
                    let j = skip_coord_label_sep(bytes, i + kw_len);
                    if let Some((st, after_st)) = parse_bracket_coord(bytes, j, true) {
                        line_step = Some(st);
                        i = after_st;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }

    BracketedCoords {
        epoch: line_epoch,
        step: line_step,
        skip_kv_span,
    }
}

fn skip_optional_epoch_stage(bytes: &[u8], start: usize) -> usize {
    let n = bytes.len();
    let j = skip_ascii_hspaces(bytes, start);
    if j >= n || bytes[j] != b'(' {
        return start;
    }
    let stage_start = j + 1;
    let mut k = stage_start;
    while k < n && (bytes[k].is_ascii_alphabetic() || bytes[k] == b'_') {
        k += 1;
    }
    let stage_len = k - stage_start;
    if (1..=16).contains(&stage_len) && k < n && bytes[k] == b')' {
        k + 1
    } else {
        start
    }
}

fn parse_plain_coord(bytes: &[u8], start: usize) -> Option<(i64, usize)> {
    let n = bytes.len();
    let mut i = start;
    let d_start = i;
    let mut coord: i64 = 0;
    while i < n && bytes[i].is_ascii_digit() {
        let digit = i64::from(bytes[i] - b'0');
        coord = coord.checked_mul(10)?.checked_add(digit)?;
        i += 1;
    }
    if i == d_start {
        return None;
    }
    let slash_pos = skip_ascii_hspaces(bytes, i);
    if slash_pos < n && bytes[slash_pos] == b'/' {
        let den_start = skip_ascii_hspaces(bytes, slash_pos + 1);
        let mut den_i = den_start;
        while den_i < n && bytes[den_i].is_ascii_digit() {
            den_i += 1;
        }
        if den_i > den_start {
            i = den_i;
        }
    }
    if i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.') {
        return None;
    }
    Some((coord, i))
}

#[inline]
fn skip_ascii_hspaces(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    i
}

fn skip_coord_label_sep(bytes: &[u8], i: usize) -> usize {
    let mut j = skip_ascii_hspaces(bytes, i);
    if j < bytes.len() && bytes[j] == b':' {
        j = skip_ascii_hspaces(bytes, j + 1);
    }
    j
}

fn parse_bracket_coord(bytes: &[u8], start: usize, require_slash: bool) -> Option<(i64, usize)> {
    let n = bytes.len();
    if start >= n || bytes[start] != b'[' {
        return None;
    }
    let mut i = skip_ascii_hspaces(bytes, start + 1);
    let d_start = i;
    let mut coord: i64 = 0;
    while i < n && bytes[i].is_ascii_digit() {
        let digit = i64::from(bytes[i] - b'0');
        coord = coord.checked_mul(10)?.checked_add(digit)?;
        i += 1;
    }
    if i == d_start {
        return None;
    }
    i = skip_ascii_hspaces(bytes, i);
    let mut has_slash = false;
    if i < n && bytes[i] == b'/' {
        has_slash = true;
        i = skip_ascii_hspaces(bytes, i + 1);
        let den_start = i;
        while i < n && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == den_start {
            return None;
        }
        i = skip_ascii_hspaces(bytes, i);
        if i < n && bytes[i] == b'(' {
            let paren_start = i + 1;
            let mut p = paren_start;
            let max_p = n.min(paren_start + 24);
            while p < max_p && !matches!(bytes[p], b')' | b'(' | b'[' | b']' | b'\n' | b'\r') {
                p += 1;
            }
            if p == paren_start || p >= n || bytes[p] != b')' {
                return None;
            }
            i = skip_ascii_hspaces(bytes, p + 1);
        }
    }
    if require_slash && !has_slash {
        return None;
    }
    if i < n && bytes[i] == b']' {
        Some((coord, i + 1))
    } else {
        None
    }
}

fn scan_average_meter_val_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || matches!(b, b'(' | b')' | b'|' | b']' | b'}') {
            break;
        }
        i += 1;
    }
    i
}

fn starts_with_error_class_prefix(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && is_key_char(bytes[i]) {
        i += 1;
    }
    i > 0 && i < bytes.len() && bytes[i] == b':' && looks_like_error_key(&line[..i])
}

fn try_extract_optuna_trial_line(
    line: &str,
    banner_epoch: Option<i64>,
) -> Option<Vec<ExtractedMetric>> {
    if is_system_error_kv_skip_line(line) || starts_with_error_class_prefix(line) {
        return None;
    }
    let bytes = line.as_bytes();
    let needle = b" finished with value:";
    let mut search_from = 0usize;

    while let Some(rel) = find_ascii_ci(&bytes[search_from..], needle) {
        let finished_pos = search_from + rel;
        search_from = finished_pos + needle.len();

        let mut num_end = finished_pos;
        while num_end > 0 && matches!(bytes[num_end - 1], b' ' | b'\t') {
            num_end -= 1;
        }
        let mut num_start = num_end;
        while num_start > 0 && bytes[num_start - 1].is_ascii_digit() {
            num_start -= 1;
        }
        if num_start == num_end {
            continue;
        }
        let mut trial_end = num_start;
        while trial_end > 0 && matches!(bytes[trial_end - 1], b' ' | b'\t') {
            trial_end -= 1;
        }
        if trial_end == num_start || trial_end < 5 {
            continue;
        }
        let trial_start = trial_end - 5;
        if !bytes[trial_start..trial_end].eq_ignore_ascii_case(b"trial") {
            continue;
        }
        if trial_start > 0
            && (bytes[trial_start - 1].is_ascii_alphanumeric() || bytes[trial_start - 1] == b'_')
        {
            continue;
        }

        let Ok(trial_num) = line[num_start..num_end].parse::<u64>() else {
            continue;
        };
        let Ok(trial_step) = i64::try_from(trial_num) else {
            continue;
        };

        let after_val = line[finished_pos + needle.len()..].trim_start();
        let Some(raw_val_tok) = after_val.split_ascii_whitespace().next() else {
            continue;
        };
        let val_tok = raw_val_tok.trim_end_matches(['.', ',', ';']);
        let Some(parsed_trial) = parse_metric_value(val_tok) else {
            continue;
        };

        let mut out = Vec::with_capacity(2);
        out.push(build_metric(
            "trial_value".to_owned(),
            Some(trial_step),
            banner_epoch,
            parsed_trial,
        ));
        if let Some(parsed_best) = parse_optuna_best_value(after_val) {
            out.push(build_metric(
                "best_value".to_owned(),
                Some(trial_step),
                banner_epoch,
                parsed_best,
            ));
        }
        return Some(out);
    }

    None
}

fn parse_optuna_best_value(tail: &str) -> Option<ParsedValue> {
    let bytes = tail.as_bytes();
    let needle = b"best is trial ";
    let mut search_from = 0usize;

    while let Some(rel) = find_ascii_ci(&bytes[search_from..], needle) {
        let pos = search_from + rel;
        search_from = pos + needle.len();
        if pos > 0 && (bytes[pos - 1].is_ascii_alphanumeric() || bytes[pos - 1] == b'_') {
            continue;
        }
        let num_start = skip_ascii_hspaces(bytes, pos + needle.len());
        let mut num_end = num_start;
        while num_end < bytes.len() && bytes[num_end].is_ascii_digit() {
            num_end += 1;
        }
        if num_end == num_start || tail[num_start..num_end].parse::<u64>().is_err() {
            continue;
        }
        let with_start = skip_ascii_hspaces(bytes, num_end);
        if with_start == num_end {
            continue;
        }
        let with_needle = b"with value:";
        if !starts_with_ascii_ci(&bytes[with_start..], with_needle) {
            continue;
        }
        let after_best = tail[with_start + with_needle.len()..].trim_start();
        let Some(raw_best_tok) = after_best.split_ascii_whitespace().next() else {
            continue;
        };
        let best_tok = raw_best_tok.trim_end_matches(['.', ',', ';']);
        if let Some(parsed_best) = parse_metric_value(best_tok) {
            return Some(parsed_best);
        }
    }

    None
}

fn try_extract_json_line(line: &str, banner_epoch: Option<i64>) -> Option<Vec<ExtractedMetric>> {
    let obj_slice = find_json_object_slice(line)?;
    let value = parse_json_object_lenient(obj_slice)?;
    let map = value.as_object()?;

    let (step, map_epoch) = extract_json_coords(map);
    let epoch = map_epoch.or(banner_epoch);

    let mut out = Vec::new();
    collect_json_metrics(map, None, step, epoch, &mut out);
    Some(out)
}

fn parse_quoted_kv_parts(trimmed: &str) -> Option<(&str, &str)> {
    let bytes = trimmed.as_bytes();
    let quote = match bytes.first().copied() {
        Some(q @ (b'"' | b'\'')) => q,
        _ => return None,
    };
    let mut i = 1;
    while i < bytes.len() && bytes[i] != quote {
        if bytes[i] == b'\\' {
            return None;
        }
        i += 1;
    }
    if i >= bytes.len() || i == 1 {
        return None;
    }
    let key_raw = &trimmed[1..i];
    if key_raw.len() < 2 || key_raw.len() > 64 {
        return None;
    }
    let after_quote = trimmed[i + 1..].trim_start();
    let after_colon = after_quote.strip_prefix(':')?.trim();
    let val_slice = after_colon
        .strip_suffix(',')
        .map_or(after_colon, str::trim_end);
    if val_slice.is_empty() {
        return None;
    }
    Some((key_raw, val_slice))
}

fn is_quoted_kv_non_metric_literal(trimmed: &str) -> bool {
    let Some((_, val_slice)) = parse_quoted_kv_parts(trimmed) else {
        return false;
    };
    let val_bytes = val_slice.as_bytes();
    let first = val_bytes[0];
    if matches!(first, b'"' | b'\'') {
        return val_bytes.len() >= 2 && val_bytes[val_bytes.len() - 1] == first;
    }
    matches!(
        val_slice,
        "true" | "false" | "True" | "False" | "null" | "None"
    )
}

fn try_extract_quoted_kv_line(line: &str, banner_epoch: Option<i64>) -> Option<ExtractedMetric> {
    let trimmed = line.trim();
    let (key_raw, raw_val_slice) = parse_quoted_kv_parts(trimmed)?;
    let key_lower = key_raw.to_ascii_lowercase();
    if is_ignored_key(&key_lower)
        || !is_valid_metric_key(&key_lower)
        || is_step_key(&key_lower)
        || is_epoch_key(&key_lower)
    {
        return None;
    }

    let val_cow = unwrap_scalar_tensor_wrappers(raw_val_slice);
    let val_slice = val_cow.as_ref();
    let val_bytes = val_slice.as_bytes();
    let first = val_bytes[0];
    if matches!(first, b'{' | b'[') {
        return None;
    }

    let parsed = if matches!(first, b'"' | b'\'') {
        if val_bytes.len() < 2 || val_bytes[val_bytes.len() - 1] != first {
            return None;
        }
        let inner = val_slice[1..val_slice.len() - 1].trim();
        if inner.is_empty() || inner.contains(first as char) {
            return None;
        }
        if let Some(special) = parse_special_float(inner) {
            ParsedValue::Special(special)
        } else if let Some(pct_str) = inner.strip_suffix('%')
            && let Some(val_f64) = parse_strict_finite_f64(pct_str.trim())
        {
            ParsedValue::Finite {
                value: val_f64,
                unit: Some("%"),
            }
        } else if let Some(p @ ParsedValue::Finite { unit, .. }) = parse_metric_value(inner)
            && (unit.is_some() || find_pm_separator(inner).is_some())
        {
            p
        } else {
            return None;
        }
    } else {
        if matches!(
            val_slice,
            "true" | "false" | "True" | "False" | "null" | "None"
        ) {
            return None;
        }
        parse_metric_value(val_slice)?
    };

    Some(build_metric(key_lower, None, banner_epoch, parsed))
}

fn extract_json_coords(map: &serde_json::Map<String, Value>) -> (Option<i64>, Option<i64>) {
    let mut step: Option<i64> = None;
    let mut epoch: Option<i64> = None;

    for (k, v) in map {
        let lower = k.to_ascii_lowercase();
        if is_step_key(&lower) {
            step = json_value_to_coord(v);
        } else if is_epoch_key(&lower) {
            epoch = json_value_to_coord(v);
        }
    }

    (step, epoch)
}

fn find_json_object_slice(line: &str) -> Option<&str> {
    let start = line.find('{')?;
    let end = line.rfind('}')?;
    if end <= start {
        return None;
    }
    Some(&line[start..=end])
}

fn parse_json_object_lenient(slice: &str) -> Option<Value> {
    if let Ok(val) = serde_json::from_str::<Value>(slice)
        && val.is_object()
    {
        return Some(val);
    }

    let unwrapped = unwrap_scalar_tensor_wrappers(slice);
    let normalized_nonfinite = replace_bare_nonfinite_json_tokens(&unwrapped);
    if let Ok(val) = serde_json::from_str::<Value>(&normalized_nonfinite)
        && val.is_object()
    {
        return Some(val);
    }

    let converted_quotes = convert_single_quoted_python_dict(&normalized_nonfinite);
    if let Ok(val) = serde_json::from_str::<Value>(&converted_quotes)
        && val.is_object()
    {
        return Some(val);
    }

    None
}

const SCALAR_WRAPPER_PREFIXES: &[&str] = &[
    "torch.tensor(",
    "numpy.float16(",
    "numpy.float32(",
    "numpy.float64(",
    "numpy.int32(",
    "numpy.int64(",
    "DeviceArray(",
    "np.float16(",
    "np.float32(",
    "np.float64(",
    "np.int32(",
    "np.int64(",
    "jnp.array(",
    "tf.Tensor(",
    "tensor(",
    "Array(",
];

fn contains_scalar_wrapper_hint(input: &str) -> bool {
    if !input.contains('(') {
        return false;
    }
    input.contains("tensor(")
        || input.contains("Tensor(")
        || input.contains("float")
        || input.contains("int")
        || input.contains("Array(")
        || input.contains("jnp.array(")
}

fn unwrap_scalar_tensor_wrappers(input: &str) -> Cow<'_, str> {
    if !contains_scalar_wrapper_hint(input) {
        return Cow::Borrowed(input);
    }

    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut out: Option<String> = None;
    let mut last_copied = 0usize;
    let mut i = 0usize;

    while i < n {
        let b = bytes[i];
        if b == b'"' {
            if let Some(close_idx) = find_closing_quote(bytes, i, b'"') {
                i = close_idx + 1;
                continue;
            }
            i += 1;
            continue;
        }
        if b == b'\'' {
            let is_apostrophe = i > 0 && bytes[i - 1].is_ascii_alphanumeric();
            if !is_apostrophe && let Some(close_idx) = find_closing_quote(bytes, i, b'\'') {
                i = close_idx + 1;
                continue;
            }
            i += 1;
            continue;
        }

        if let Some(prefix_len) = match_scalar_wrapper_prefix(input, i) {
            let open_paren_idx = i + prefix_len - 1;
            if let Some((end_idx, scalar)) = parse_scalar_wrapper_at(input, open_paren_idx) {
                let buf = out.get_or_insert_with(|| String::with_capacity(n));
                buf.push_str(&input[last_copied..i]);
                buf.push_str(&scalar);
                last_copied = end_idx;
                i = end_idx;
                continue;
            }
        }

        i += 1;
    }

    match out {
        Some(mut buf) => {
            if last_copied < n {
                buf.push_str(&input[last_copied..]);
            }
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(input),
    }
}

fn find_closing_quote(bytes: &[u8], open_idx: usize, quote: u8) -> Option<usize> {
    let mut i = open_idx + 1;
    let n = bytes.len();
    while i < n {
        if bytes[i] == b'\\' && i + 1 < n {
            i += 2;
            continue;
        }
        if bytes[i] == quote {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn match_scalar_wrapper_prefix(input: &str, idx: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    if idx > 0 {
        let prev = bytes[idx - 1];
        if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'.' {
            return None;
        }
    }
    if !matches!(bytes[idx], b't' | b'n' | b'D' | b'j' | b'A') {
        return None;
    }
    let rest = &input[idx..];
    for &prefix in SCALAR_WRAPPER_PREFIXES {
        if rest.starts_with(prefix) {
            return Some(prefix.len());
        }
    }
    None
}

fn scan_balanced_wrapper(
    bytes: &[u8],
    open_paren_idx: usize,
    mut top_commas: Option<&mut Vec<usize>>,
) -> Option<usize> {
    let n = bytes.len();
    let mut j = open_paren_idx + 1;
    let mut paren_depth: usize = 0;
    let mut bracket_depth: usize = 0;
    let mut brace_depth: usize = 0;
    let mut angle_depth: usize = 0;
    let mut in_single = false;
    let mut in_double = false;

    while j < n {
        let b = bytes[j];
        if in_single {
            if b == b'\\' && j + 1 < n {
                j += 2;
                continue;
            }
            if b == b'\'' {
                in_single = false;
            }
            j += 1;
            continue;
        }
        if in_double {
            if b == b'\\' && j + 1 < n {
                j += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            j += 1;
            continue;
        }

        match b {
            b'\'' => in_single = true,
            b'"' => in_double = true,
            b'(' => paren_depth += 1,
            b')' => {
                if paren_depth == 0 {
                    if bracket_depth == 0 && brace_depth == 0 && angle_depth == 0 {
                        return Some(j);
                    }
                    return None;
                }
                paren_depth -= 1;
            }
            b'[' => bracket_depth += 1,
            b']' => {
                bracket_depth = bracket_depth.checked_sub(1)?;
            }
            b'{' => brace_depth += 1,
            b'}' => {
                brace_depth = brace_depth.checked_sub(1)?;
            }
            b'<' => angle_depth += 1,
            b'>' => {
                angle_depth = angle_depth.checked_sub(1)?;
            }
            b',' if paren_depth == 0
                && bracket_depth == 0
                && brace_depth == 0
                && angle_depth == 0 =>
            {
                if let Some(commas) = top_commas.as_mut() {
                    commas.push(j);
                }
            }
            _ => {}
        }
        j += 1;
    }

    None
}

fn find_balanced_wrapper_end(bytes: &[u8], open_paren_idx: usize) -> Option<usize> {
    scan_balanced_wrapper(bytes, open_paren_idx, None).map(|close_idx| close_idx + 1)
}

fn parse_scalar_wrapper_at(input: &str, open_paren_idx: usize) -> Option<(usize, Cow<'_, str>)> {
    let mut top_commas: Vec<usize> = Vec::new();
    let close_idx = scan_balanced_wrapper(input.as_bytes(), open_paren_idx, Some(&mut top_commas))?;
    let first_end = top_commas.first().copied().unwrap_or(close_idx);
    let first_arg = input[open_paren_idx + 1..first_end].trim();
    let scalar_literal = normalize_scalar_wrapper_number(first_arg)?;

    for (idx, &comma_pos) in top_commas.iter().enumerate() {
        let arg_end = top_commas.get(idx + 1).copied().unwrap_or(close_idx);
        let kwarg = input[comma_pos + 1..arg_end].trim();
        if !is_valid_wrapper_metadata_kwarg(kwarg) {
            return None;
        }
    }

    Some((close_idx + 1, scalar_literal))
}

fn normalize_scalar_wrapper_number(raw: &str) -> Option<Cow<'_, str>> {
    if raw.is_empty() {
        return None;
    }
    if let Some(special) = parse_special_float(raw) {
        return Some(Cow::Borrowed(match special {
            MetricSpecialValue::Nan => "NaN",
            MetricSpecialValue::PosInf => "inf",
            MetricSpecialValue::NegInf => "-inf",
        }));
    }
    parse_strict_finite_f64(raw)?;

    let without_plus = raw.strip_prefix('+').unwrap_or(raw);
    let (sign, unsigned) = match without_plus.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", without_plus),
    };
    let exp_pos = unsigned.find(['e', 'E']);
    let (mantissa, exponent) = match exp_pos {
        Some(pos) => (&unsigned[..pos], &unsigned[pos..]),
        None => (unsigned, ""),
    };
    let needs_leading_zero = mantissa.starts_with('.');
    let needs_trailing_zero = mantissa.ends_with('.');
    if !needs_leading_zero && !needs_trailing_zero && raw.len() == without_plus.len() {
        return Some(Cow::Borrowed(raw));
    }

    let mut out = String::with_capacity(without_plus.len() + 2);
    out.push_str(sign);
    if needs_leading_zero {
        out.push('0');
    }
    out.push_str(mantissa);
    if needs_trailing_zero {
        out.push('0');
    }
    out.push_str(exponent);
    Some(Cow::Owned(out))
}

fn is_valid_wrapper_metadata_kwarg(kwarg: &str) -> bool {
    let Some((raw_key, raw_val)) = kwarg.split_once('=') else {
        return false;
    };
    let key = raw_key.trim();
    let val = raw_val.trim();
    let key_bytes = key.as_bytes();
    if key_bytes.is_empty() || key_bytes.len() > 32 || val.is_empty() {
        return false;
    }
    if !key_bytes[0].is_ascii_alphabetic() && key_bytes[0] != b'_' {
        return false;
    }
    if !key_bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return false;
    }
    if key == "shape" {
        return val
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .is_some_and(|inner| inner.trim().is_empty());
    }
    true
}

fn push_next_utf8_char(input: &str, bytes: &[u8], i: usize, out: &mut String) -> usize {
    let b = bytes[i];
    if b < 0x80 {
        out.push(b as char);
        i + 1
    } else if input.is_char_boundary(i)
        && let Some(ch) = input[i..].chars().next()
    {
        out.push(ch);
        i + ch.len_utf8()
    } else {
        i + 1
    }
}

fn replace_bare_nonfinite_json_tokens(input: &str) -> String {
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n + 16);
    let mut i = 0;
    let mut in_double = false;
    let mut in_single = false;

    while i < n {
        let b = bytes[i];
        if in_double {
            if b == b'\\' && i + 1 < n {
                out.push('\\');
                i = push_next_utf8_char(input, bytes, i + 1, &mut out);
            } else if b == b'"' {
                out.push('"');
                in_double = false;
                i += 1;
            } else {
                i = push_next_utf8_char(input, bytes, i, &mut out);
            }
            continue;
        }
        if in_single {
            if b == b'\\' && i + 1 < n {
                out.push('\\');
                i = push_next_utf8_char(input, bytes, i + 1, &mut out);
            } else if b == b'\'' {
                out.push('\'');
                in_single = false;
                i += 1;
            } else {
                i = push_next_utf8_char(input, bytes, i, &mut out);
            }
            continue;
        }

        if b == b'"' {
            in_double = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_single = true;
            out.push('\'');
            i += 1;
            continue;
        }

        if let Some((replacement, consumed)) = match_bare_nonfinite_at(input, i) {
            out.push_str(replacement);
            i += consumed;
            continue;
        }

        i = push_next_utf8_char(input, bytes, i, &mut out);
    }

    out
}

fn match_bare_nonfinite_at(input: &str, idx: usize) -> Option<(&'static str, usize)> {
    let bytes = input.as_bytes();
    if idx > 0 {
        let prev = bytes[idx - 1];
        if prev.is_ascii_alphanumeric() || prev == b'_' {
            return None;
        }
    }
    let rest = &input[idx..];
    let candidates: [(&str, &str); 9] = [
        ("-Infinity", "\"-Infinity\""),
        ("+Infinity", "\"+Infinity\""),
        ("Infinity", "\"Infinity\""),
        ("-inf", "\"-inf\""),
        ("+inf", "\"+inf\""),
        ("inf", "\"inf\""),
        ("NaN", "\"NaN\""),
        ("nan", "\"nan\""),
        ("None", "null"),
    ];
    for (pat, repl) in candidates {
        if rest.starts_with(pat) {
            let after_idx = idx + pat.len();
            let boundary_ok = after_idx == bytes.len()
                || (!bytes[after_idx].is_ascii_alphanumeric() && bytes[after_idx] != b'_');
            if boundary_ok {
                return Some((repl, pat.len()));
            }
        }
    }
    None
}

fn convert_single_quoted_python_dict(input: &str) -> String {
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n + 16);
    let mut i = 0;
    let mut in_double = false;
    let mut in_single = false;

    while i < n {
        let b = bytes[i];
        if in_double {
            if b == b'\\' && i + 1 < n {
                out.push('\\');
                i = push_next_utf8_char(input, bytes, i + 1, &mut out);
            } else if b == b'"' {
                out.push('"');
                in_double = false;
                i += 1;
            } else {
                i = push_next_utf8_char(input, bytes, i, &mut out);
            }
            continue;
        }
        if in_single {
            if b == b'\\' && i + 1 < n {
                let next = bytes[i + 1];
                if next == b'\'' {
                    out.push('\'');
                    i += 2;
                } else {
                    out.push('\\');
                    i = push_next_utf8_char(input, bytes, i + 1, &mut out);
                }
                continue;
            }
            if b == b'"' {
                out.push_str("\\\"");
                i += 1;
                continue;
            }
            if b == b'\'' {
                in_single = false;
                out.push('"');
                i += 1;
                continue;
            }
            i = push_next_utf8_char(input, bytes, i, &mut out);
            continue;
        }

        if b == b'"' {
            in_double = true;
            out.push('"');
            i += 1;
        } else if b == b'\'' {
            in_single = true;
            out.push('"');
            i += 1;
        } else {
            i = push_next_utf8_char(input, bytes, i, &mut out);
        }
    }

    out
}

fn collect_json_metrics(
    map: &serde_json::Map<String, Value>,
    prefix: Option<&str>,
    step: Option<i64>,
    epoch: Option<i64>,
    out: &mut Vec<ExtractedMetric>,
) {
    for (raw_key, val) in map {
        let key_lower = raw_key.to_ascii_lowercase();
        if is_step_key(&key_lower)
            || is_epoch_key(&key_lower)
            || is_ignored_key(&key_lower)
            || !is_valid_metric_key(&key_lower)
        {
            continue;
        }

        match val {
            Value::Number(num) => {
                if let Some(f) = num.as_f64() {
                    let metric_name = qualify_json_key(prefix, &key_lower);
                    out.push(build_metric(
                        metric_name,
                        step,
                        epoch,
                        ParsedValue::Finite {
                            value: f,
                            unit: None,
                        },
                    ));
                }
            }
            Value::String(s) => {
                let trimmed = s.trim();
                if let Some(special) = parse_special_float(trimmed) {
                    let metric_name = qualify_json_key(prefix, &key_lower);
                    out.push(build_metric(
                        metric_name,
                        step,
                        epoch,
                        ParsedValue::Special(special),
                    ));
                } else if let Some(pct_str) = trimmed.strip_suffix('%')
                    && let Some(val_f64) = parse_strict_finite_f64(pct_str.trim())
                {
                    let metric_name = qualify_json_key(prefix, &key_lower);
                    out.push(build_metric(
                        metric_name,
                        step,
                        epoch,
                        ParsedValue::Finite {
                            value: val_f64,
                            unit: Some("%"),
                        },
                    ));
                } else if let Some(parsed @ ParsedValue::Finite { unit, .. }) =
                    parse_metric_value(trimmed)
                    && (unit.is_some() || find_pm_separator(trimmed).is_some())
                {
                    let metric_name = qualify_json_key(prefix, &key_lower);
                    out.push(build_metric(metric_name, step, epoch, parsed));
                }
            }
            Value::Object(nested) => {
                let (nested_step, nested_epoch) = extract_json_coords(nested);
                let eff_step = nested_step.or(step);
                let eff_epoch = nested_epoch.or(epoch);
                let next_prefix = if is_wrapper_object_key(&key_lower) {
                    prefix.map(str::to_owned)
                } else {
                    Some(qualify_json_key(prefix, &key_lower))
                };
                collect_json_metrics(nested, next_prefix.as_deref(), eff_step, eff_epoch, out);
            }
            Value::Null | Value::Bool(_) | Value::Array(_) => {}
        }
    }
}

fn qualify_json_key(prefix: Option<&str>, key: &str) -> String {
    match prefix {
        Some(p) if !p.is_empty() => format!("{p}_{key}"),
        _ => key.to_owned(),
    }
}

fn is_wrapper_object_key(key: &str) -> bool {
    matches!(key, "metrics" | "scalars" | "values" | "results" | "logs")
}

fn json_value_to_coord(val: &Value) -> Option<i64> {
    match val {
        Value::Number(num) => num
            .as_i64()
            .or_else(|| num.as_f64().and_then(float_to_coord)),
        _ => None,
    }
}

fn float_to_coord(value: f64) -> Option<i64> {
    if !value.is_finite() {
        return None;
    }
    let rounded = value.round();
    if (value - rounded).abs() <= 1e-9 && rounded >= i64::MIN as f64 && rounded <= i64::MAX as f64 {
        Some(rounded as i64)
    } else if value >= 0.0 && value <= i64::MAX as f64 {
        Some(value.floor() as i64)
    } else {
        None
    }
}

struct KvScanOutput {
    step: Option<i64>,
    epoch: Option<i64>,
    pairs: Vec<(String, ParsedValue, bool)>,
}

fn canonical_split_paren_prefix(key_raw: &str) -> Option<&'static str> {
    if key_raw.len() < 3 || key_raw.len() > 10 || !key_raw.is_ascii() {
        return None;
    }
    if key_raw.eq_ignore_ascii_case("train") {
        Some("train")
    } else if key_raw.eq_ignore_ascii_case("val") {
        Some("val")
    } else if key_raw.eq_ignore_ascii_case("valid") {
        Some("valid")
    } else if key_raw.eq_ignore_ascii_case("validation") {
        Some("validation")
    } else if key_raw.eq_ignore_ascii_case("test") {
        Some("test")
    } else if key_raw.eq_ignore_ascii_case("eval") {
        Some("eval")
    } else if key_raw.eq_ignore_ascii_case("dev") {
        Some("dev")
    } else {
        None
    }
}

fn find_split_group_close_paren(bytes: &[u8], open_idx: usize, max_rparen: usize) -> Option<usize> {
    let mut depth = 1usize;
    let mut i = open_idx + 1;
    let limit = max_rparen.min(bytes.len().saturating_sub(1));
    while i <= limit {
        match bytes[i] {
            b'(' => {
                depth += 1;
                if depth > 2 {
                    return None;
                }
            }
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn qualify_split_metric_name(split_prefix: &str, inner_name: String) -> String {
    if let Some(rest) = inner_name.strip_prefix(split_prefix)
        && rest.starts_with(['/', '_'])
    {
        return inner_name;
    }
    format!("{split_prefix}/{inner_name}")
}

fn is_valid_pct_key_prefix(prefix: &str) -> bool {
    let bytes = prefix.as_bytes();
    bytes.len() >= 2
        && bytes.len() <= 60
        && bytes[0].is_ascii_alphabetic()
        && bytes[bytes.len() - 1].is_ascii_alphanumeric()
}

fn scan_kv_pairs(
    line: &str,
    skip_kv_span: Option<(usize, usize)>,
    is_chunk_head_line: bool,
    has_percent: bool,
    has_lparen: bool,
    allow_split_parens: bool,
) -> KvScanOutput {
    let check_wrapper_skip = has_lparen && line.contains('(');
    let mut line_step: Option<i64> = None;
    let mut line_epoch: Option<i64> = None;
    let mut raw_pairs: Vec<(String, ParsedValue, bool)> = Vec::new();
    let mut key_buf = [0u8; 64];

    let bytes = line.as_bytes();
    let n = bytes.len();
    let last_rparen = if allow_split_parens && has_lparen {
        bytes.iter().rposition(|&b| b == b')')
    } else {
        None
    };
    let mut i = 0;

    while i < n {
        if let Some((skip_start, skip_end)) = skip_kv_span
            && i >= skip_start
            && i < skip_end
        {
            i = skip_end;
            continue;
        }
        let b = bytes[i];
        if b == b':' && bytes[i..].starts_with(b"://") {
            i += 3;
            while i < n && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            continue;
        }

        if check_wrapper_skip
            && let Some(prefix_len) = match_scalar_wrapper_prefix(line, i)
            && let Some(end_idx) = find_balanced_wrapper_end(bytes, i + prefix_len - 1)
        {
            i = end_idx;
            continue;
        }

        if b.is_ascii_alphabetic() && is_key_boundary(bytes, i) {
            let key_start = i;
            let mut k_end = i;
            while k_end < n && is_key_char(bytes[k_end]) {
                k_end += 1;
            }
            let mut key_len = k_end - key_start;
            let mut key_raw = &line[key_start..k_end];

            if let Some(max_rparen) = last_rparen
                && let Some(split_prefix) = canonical_split_paren_prefix(key_raw)
            {
                let paren_pos = skip_ascii_hspaces(bytes, k_end);
                if paren_pos < max_rparen
                    && bytes[paren_pos] == b'('
                    && let Some(close_idx) =
                        find_split_group_close_paren(bytes, paren_pos, max_rparen)
                {
                    let inner = &line[paren_pos + 1..close_idx];
                    if inner.contains([':', '=']) {
                        let inner_has_percent = has_percent && inner.contains('%');
                        let inner_has_lparen = inner.contains('(');
                        let inner_scan = scan_kv_pairs(
                            inner,
                            None,
                            false,
                            inner_has_percent,
                            inner_has_lparen,
                            false,
                        );
                        if !inner_scan.pairs.is_empty() {
                            if line_step.is_none() && inner_scan.step.is_some() {
                                line_step = inner_scan.step;
                            }
                            if line_epoch.is_none() && inner_scan.epoch.is_some() {
                                line_epoch = inner_scan.epoch;
                            }
                            for (inner_name, parsed, _) in inner_scan.pairs {
                                let prefixed = qualify_split_metric_name(split_prefix, inner_name);
                                if !is_ignored_key(&prefixed) && is_valid_metric_key(&prefixed) {
                                    raw_pairs.push((prefixed, parsed, false));
                                }
                            }
                            i = close_idx + 1;
                            continue;
                        }
                    }
                }
            }

            let trailing_pct =
                k_end < n && bytes[k_end] == b'%' && is_valid_pct_key_prefix(key_raw);
            let sacrebleu_sep = if !trailing_pct
                && k_end < n
                && bytes[k_end] == b'+'
                && key_raw.eq_ignore_ascii_case("bleu")
            {
                scan_sacrebleu_v1_signature_eq(bytes, k_end)
            } else {
                None
            };
            let mut sep = if let Some(eq_pos) = sacrebleu_sep {
                eq_pos
            } else if trailing_pct {
                k_end + 1
            } else {
                k_end
            };
            if sacrebleu_sep.is_none() {
                while sep < n && matches!(bytes[sep], b' ' | b'\t') {
                    sep += 1;
                }
            }

            if sep < n && (bytes[sep] == b'=' || bytes[sep] == b':') {
                let mut delim = bytes[sep];
                if delim == b':' && bytes[sep..].starts_with(b"://") {
                    i = sep + 3;
                    while i < n && !bytes[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    continue;
                }
                if !trailing_pct && delim == b':' && sep == k_end {
                    match scan_iou_range_key(line, bytes, key_start, k_end) {
                        IouRangeScan::NotApplicable => {}
                        IouRangeScan::Matched { key_end, real_sep } => {
                            k_end = key_end;
                            key_len = k_end - key_start;
                            key_raw = &line[key_start..k_end];
                            sep = real_sep;
                            delim = bytes[sep];
                        }
                        IouRangeScan::Malformed { skip_to } => {
                            i = skip_to;
                            continue;
                        }
                    }
                }
                if delim == b':'
                    && (looks_like_filename_key(key_raw) || looks_like_error_key(key_raw))
                {
                    i = sep + 1;
                    continue;
                }

                let mut v_start = sep + 1;
                while v_start < n && matches!(bytes[v_start], b' ' | b'\t') {
                    v_start += 1;
                }
                let max_key_len = if trailing_pct { 60 } else { 64 };
                if v_start < n && (2..=max_key_len).contains(&key_len) {
                    let v_end = scan_value_token_end(bytes, v_start);
                    let val_raw = trim_value_punctuation(&line[v_start..v_end]);

                    if delim == b'='
                        && !trailing_pct
                        && matches_multiword_eq_ignored_key(bytes, key_start, k_end)
                    {
                        i = v_end;
                        continue;
                    }

                    let key_lower = lowercase_ascii_into(key_raw.as_bytes(), &mut key_buf);

                    if !trailing_pct && is_step_key(key_lower) {
                        if let Some(coord) = parse_coord_token(val_raw) {
                            line_step = Some(coord);
                        }
                        i = v_end;
                        continue;
                    }
                    if !trailing_pct && is_epoch_key(key_lower) {
                        if let Some(coord) = parse_coord_token(val_raw) {
                            line_epoch = Some(coord);
                        }
                        i = v_end;
                        continue;
                    }
                    let metric_name = if trailing_pct {
                        format!("{key_lower}_pct")
                    } else {
                        key_lower.to_owned()
                    };
                    if !is_ignored_key(&metric_name)
                        && is_valid_metric_key(&metric_name)
                        && !looks_like_user_at_host_port(&metric_name, delim, sep, v_start)
                    {
                        let mut chosen_end = v_end;
                        let mut parsed = if has_percent
                            && has_lparen
                            && let Some((frac_parsed, frac_end)) =
                                try_parse_kv_fraction_percent(line, bytes, v_start)
                        {
                            chosen_end = frac_end;
                            Some(frac_parsed)
                        } else if let Some(pm_end) =
                            try_extend_kv_pm_span(line, bytes, v_start, v_end)
                        {
                            let pm_raw = trim_value_punctuation(&line[v_start..pm_end]);
                            if let Some(pm_parsed) = parse_metric_value(pm_raw) {
                                chosen_end = pm_end;
                                Some(pm_parsed)
                            } else {
                                parse_metric_value(val_raw)
                            }
                        } else {
                            parse_metric_value(val_raw)
                        };
                        if let Some(ParsedValue::Finite { value, unit: None }) = parsed
                            && let Some((unit, unit_end)) =
                                try_consume_spaced_unit(line, bytes, chosen_end)
                        {
                            parsed = Some(ParsedValue::Finite {
                                value,
                                unit: Some(unit),
                            });
                            chosen_end = unit_end;
                        }
                        if trailing_pct
                            && let Some(ParsedValue::Finite { value, unit: None }) = parsed
                        {
                            parsed = Some(ParsedValue::Finite {
                                value,
                                unit: Some("%"),
                            });
                        }
                        if let Some(parsed) = parsed {
                            let at_chunk_start = is_chunk_head_line && key_start == 0;
                            raw_pairs.push((metric_name, parsed, at_chunk_start));
                            i = chosen_end;
                            continue;
                        }
                    }
                }
            }
            i = k_end;
            continue;
        }
        i += 1;
    }

    KvScanOutput {
        step: line_step,
        epoch: line_epoch,
        pairs: raw_pairs,
    }
}

fn extract_kv_line(
    line: &str,
    banner_epoch: Option<i64>,
    is_chunk_head_line: bool,
    has_percent: bool,
    has_lbracket: bool,
    has_lparen: bool,
) -> (Vec<ExtractedMetric>, Option<i64>, bool) {
    let unwrapped = if has_lparen {
        unwrap_scalar_tensor_wrappers(line)
    } else {
        Cow::Borrowed(line)
    };
    let line = unwrapped.as_ref();
    let bracket_coords = if has_lbracket {
        parse_bracketed_coords(line)
    } else {
        BracketedCoords::default()
    };
    let scan = scan_kv_pairs(
        line,
        bracket_coords.skip_kv_span,
        is_chunk_head_line,
        has_percent,
        has_lparen,
        has_lparen,
    );
    let mut line_step = scan.step;
    let mut line_epoch = scan.epoch;
    let raw_pairs = scan.pairs;

    if line_epoch.is_none() {
        line_epoch = bracket_coords
            .epoch
            .or_else(|| extract_bare_coord(line, b"epoch"));
    }

    if raw_pairs.is_empty() && line_epoch.is_none() {
        return (Vec::new(), None, false);
    }

    if is_system_error_kv_skip_line(line) || (has_percent && is_incomplete_progress_bar_line(line))
    {
        return (Vec::new(), None, false);
    }

    if !raw_pairs.is_empty() && line_step.is_none() {
        line_step = extract_bare_coord(line, b"step")
            .or(bracket_coords.step)
            .or_else(|| extract_bare_coord(line, b"iteration"))
            .or_else(|| extract_bare_coord(line, b"iter"));
    }

    let effective_epoch = line_epoch.or(banner_epoch);
    let mut metrics = Vec::with_capacity(raw_pairs.len());
    for (name, parsed, at_chunk_start) in raw_pairs {
        if at_chunk_start
            && line_step.is_none()
            && line_epoch.is_none()
            && is_truncated_ignored_key_suffix(&name)
        {
            continue;
        }
        metrics.push(build_metric(name, line_step, effective_epoch, parsed));
    }
    let had_metrics = !metrics.is_empty();

    (metrics, line_epoch, had_metrics)
}

fn lowercase_ascii_into<'a>(src: &[u8], buf: &'a mut [u8; 64]) -> &'a str {
    let len = src.len().min(64);
    let mut i = 0;
    while i < len {
        buf[i] = src[i].to_ascii_lowercase();
        i += 1;
    }
    std::str::from_utf8(&buf[..len]).unwrap_or_default()
}

fn extract_bare_coord(line: &str, keyword_lower: &[u8]) -> Option<i64> {
    let bytes = line.as_bytes();
    let klen = keyword_lower.len();
    let mut pos = 0;

    while let Some(rel) = find_ascii_ci(&bytes[pos..], keyword_lower) {
        let idx = pos + rel;
        let left_ok = idx == 0 || !is_key_char(bytes[idx - 1]);
        let after = idx + klen;
        let right_ok = after < bytes.len() && bytes[after].is_ascii_whitespace();
        if left_ok && right_ok {
            let mut j = after;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let v_end = scan_value_token_end(bytes, j);
            let token = trim_value_punctuation(&line[j..v_end]);
            if let Some(coord) = parse_coord_token(token) {
                return Some(coord);
            }
        }
        pos = idx + klen;
    }

    None
}

fn parse_coord_token(token: &str) -> Option<i64> {
    let head = token.split('/').next().unwrap_or(token).trim();
    if head.is_empty() {
        return None;
    }
    if let Ok(int_val) = head.parse::<i64>() {
        return Some(int_val);
    }
    let head_bytes = head.as_bytes();
    if let Some(len) = scan_thousands_grouped_number_prefix(head_bytes)
        && len == head_bytes.len()
    {
        return parse_metric_number_str(head, true).and_then(float_to_coord);
    }
    parse_strict_finite_f64(head).and_then(float_to_coord)
}

#[inline]
fn is_key_boundary(bytes: &[u8], idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    let prev = bytes[idx - 1];
    matches!(
        prev,
        b' ' | b'\t' | b',' | b';' | b'|' | b'[' | b'(' | b'{' | b'"' | b'\''
    )
}

#[inline]
fn is_key_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/' | b'@')
}

enum IouRangeScan {
    NotApplicable,
    Matched { key_end: usize, real_sep: usize },
    Malformed { skip_to: usize },
}

fn is_iou_threshold_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    if bytes.is_empty() || bytes.len() > 8 {
        return false;
    }
    let mut dot_pos: Option<usize> = None;
    for (idx, &b) in bytes.iter().enumerate() {
        if b.is_ascii_digit() {
            continue;
        }
        if b == b'.' && dot_pos.is_none() {
            dot_pos = Some(idx);
            continue;
        }
        return false;
    }
    match dot_pos {
        None => true,
        Some(pos) => pos > 0 && pos + 1 < bytes.len(),
    }
}

fn looks_like_ipv4_suffix(suffix: &str) -> bool {
    let mut dots = 0u8;
    let mut seg_len = 0usize;
    for &b in suffix.as_bytes() {
        if b.is_ascii_digit() {
            seg_len += 1;
        } else if b == b'.' {
            if seg_len == 0 {
                return false;
            }
            dots = dots.saturating_add(1);
            seg_len = 0;
        } else {
            return false;
        }
    }
    dots >= 2 && seg_len > 0
}

fn scan_sacrebleu_v1_signature_eq(bytes: &[u8], plus_pos: usize) -> Option<usize> {
    let n = bytes.len();
    if plus_pos >= n || bytes[plus_pos] != b'+' {
        return None;
    }
    let max_end = (plus_pos + 256).min(n);
    let mut pos = plus_pos;
    let mut segment_count = 0usize;
    let mut has_dotted_segment = false;

    while pos < max_end && bytes[pos] == b'+' {
        pos += 1;
        let seg_start = pos;
        if seg_start >= max_end || !bytes[seg_start].is_ascii_alphabetic() {
            return None;
        }
        let mut seg_has_dot = false;
        let mut prev_dot = false;
        while pos < max_end
            && (bytes[pos].is_ascii_alphanumeric() || matches!(bytes[pos], b'.' | b'_' | b'-'))
        {
            if bytes[pos] == b'.' {
                if prev_dot {
                    return None;
                }
                seg_has_dot = true;
                prev_dot = true;
            } else {
                prev_dot = false;
            }
            pos += 1;
        }
        if pos == seg_start || prev_dot {
            return None;
        }
        if seg_has_dot {
            has_dotted_segment = true;
        }
        segment_count += 1;
    }

    if segment_count == 0 || !has_dotted_segment {
        return None;
    }

    let eq_pos = skip_ascii_hspaces(bytes, pos);
    if eq_pos < n && bytes[eq_pos] == b'=' {
        Some(eq_pos)
    } else {
        None
    }
}

fn scan_iou_range_key(line: &str, bytes: &[u8], key_start: usize, k_end: usize) -> IouRangeScan {
    let n = bytes.len();
    let key_raw = &line[key_start..k_end];
    let Some(at_rel) = key_raw.rfind('@') else {
        return IouRangeScan::NotApplicable;
    };
    if at_rel == 0 || key_raw[..at_rel].contains('@') {
        return IouRangeScan::NotApplicable;
    }
    let low = &key_raw[at_rel + 1..];
    if !is_iou_threshold_token(low) {
        return IouRangeScan::NotApplicable;
    }
    let high_start = k_end + 1;
    if high_start >= n || !bytes[high_start].is_ascii_digit() {
        return IouRangeScan::NotApplicable;
    }
    let mut high_end = high_start;
    while high_end < n && (bytes[high_end].is_ascii_digit() || bytes[high_end] == b'.') {
        high_end += 1;
    }
    let high = &line[high_start..high_end];
    if !is_iou_threshold_token(high) {
        return IouRangeScan::NotApplicable;
    }

    let next_sep = skip_ascii_hspaces(bytes, high_end);
    if next_sep >= n {
        return IouRangeScan::NotApplicable;
    }
    let next_byte = bytes[next_sep];
    if next_byte == b'=' {
        return IouRangeScan::Matched {
            key_end: high_end,
            real_sep: next_sep,
        };
    }
    if next_byte == b':' {
        if bytes[next_sep..].starts_with(b"://") {
            return IouRangeScan::NotApplicable;
        }
        let after_colon = next_sep + 1;
        if after_colon >= n {
            return IouRangeScan::Malformed { skip_to: n };
        }
        if matches!(bytes[after_colon], b' ' | b'\t') {
            return IouRangeScan::Matched {
                key_end: high_end,
                real_sep: next_sep,
            };
        }
        let val_end = scan_value_token_end(bytes, after_colon);
        let raw_after = &line[after_colon..val_end];
        if raw_after.contains([':', '=']) {
            return IouRangeScan::Malformed { skip_to: val_end };
        }
        let trimmed_after = trim_value_punctuation(raw_after);
        if parse_metric_value(trimmed_after).is_some() {
            return IouRangeScan::Matched {
                key_end: high_end,
                real_sep: next_sep,
            };
        }
        return IouRangeScan::Malformed { skip_to: val_end };
    }

    IouRangeScan::NotApplicable
}

fn is_hf_trainer_startup_banner_line(line: &str) -> bool {
    let Some((raw_lhs, raw_rhs)) = line.split_once('=') else {
        return false;
    };
    let rhs = raw_rhs.trim();
    if rhs.is_empty() || rhs.contains(['=', ':']) {
        return false;
    }
    let rhs_has_single_token = !rhs.bytes().any(|b| b.is_ascii_whitespace());
    if !rhs_has_single_token && parse_metric_value(rhs).is_none() {
        return false;
    }
    let mut lhs = raw_lhs.trim_end();
    if lhs.ends_with(')')
        && let Some(open_idx) = lhs.rfind('(')
    {
        lhs = lhs[..open_idx].trim_end();
    }
    let lhs_bytes = lhs.as_bytes();
    const HF_BANNER_SUFFIXES: [&[u8]; 8] = [
        b"num examples",
        b"num epochs",
        b"instantaneous batch size per device",
        b"total train batch size",
        b"total eval batch size",
        b"gradient accumulation steps",
        b"total optimization steps",
        b"number of trainable parameters",
    ];
    for suffix in HF_BANNER_SUFFIXES {
        if lhs_bytes.len() >= suffix.len() {
            let start = lhs_bytes.len() - suffix.len();
            if (start == 0 || !is_key_char(lhs_bytes[start - 1]))
                && lhs_bytes[start..].eq_ignore_ascii_case(suffix)
            {
                return true;
            }
        }
    }
    false
}

fn matches_multiword_eq_ignored_key(bytes: &[u8], key_start: usize, k_end: usize) -> bool {
    let mut word_spans: [(usize, usize); 4] = [(key_start, k_end); 4];
    let mut count = 1usize;
    let mut pos = key_start;

    while count < 4 {
        let mut ws_start = pos;
        while ws_start > 0 && matches!(bytes[ws_start - 1], b' ' | b'\t') {
            ws_start -= 1;
        }
        if ws_start == pos || ws_start == 0 {
            break;
        }
        let w_end = ws_start;
        let mut w_start = w_end;
        while w_start > 0
            && (bytes[w_start - 1].is_ascii_alphanumeric()
                || matches!(bytes[w_start - 1], b'_' | b'-'))
        {
            w_start -= 1;
        }
        let left_boundary_ok =
            is_key_boundary(bytes, w_start) || (w_start > 0 && bytes[w_start - 1] == b':');
        if w_start == w_end || !left_boundary_ok {
            break;
        }
        word_spans[count] = (w_start, w_end);
        count += 1;
        pos = w_start;

        let mut buf = [0u8; 64];
        let mut len = 0usize;
        let mut fits = true;
        let mut idx = count;
        while idx > 0 {
            idx -= 1;
            if len > 0 {
                if len >= buf.len() {
                    fits = false;
                    break;
                }
                buf[len] = b'_';
                len += 1;
            }
            let (s, e) = word_spans[idx];
            if len + (e - s) > buf.len() {
                fits = false;
                break;
            }
            let mut k = s;
            while k < e {
                let b = bytes[k];
                buf[len] = if b == b'-' {
                    b'_'
                } else {
                    b.to_ascii_lowercase()
                };
                len += 1;
                k += 1;
            }
        }
        if fits
            && let Ok(candidate) = std::str::from_utf8(&buf[..len])
            && is_ignored_key(candidate)
        {
            return true;
        }
    }

    false
}

fn is_valid_metric_key(key: &str) -> bool {
    let bytes = key.as_bytes();
    if bytes.len() < 2 || bytes.len() > 64 {
        return false;
    }
    if !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    if !bytes[bytes.len() - 1].is_ascii_alphanumeric() {
        return false;
    }
    if key.contains("://") || key.contains("..") || looks_like_filename_key(key) {
        return false;
    }

    let mut segment_count = 0usize;
    let mut saw_iou_range = false;
    for seg in key.split('/') {
        if saw_iou_range {
            return false;
        }
        segment_count += 1;
        if seg.is_empty() || segment_count > 4 {
            return false;
        }
        let seg_bytes = seg.as_bytes();
        if !seg_bytes[0].is_ascii_alphabetic() {
            return false;
        }
        if !seg_bytes[seg_bytes.len() - 1].is_ascii_alphanumeric() {
            return false;
        }
        if let Some(at_pos) = seg.find('@') {
            let prefix = &seg[..at_pos];
            let suffix = &seg[at_pos + 1..];
            if prefix.is_empty()
                || suffix.is_empty()
                || prefix.contains(':')
                || suffix.contains('@')
            {
                return false;
            }
            if !prefix.as_bytes()[prefix.len() - 1].is_ascii_alphanumeric() {
                return false;
            }
            if !suffix.as_bytes()[0].is_ascii_alphanumeric() {
                return false;
            }
            if let Some((low, high)) = suffix.split_once(':') {
                if !is_iou_threshold_token(low) || !is_iou_threshold_token(high) {
                    return false;
                }
                saw_iou_range = true;
            } else if looks_like_domain_suffix(suffix) || looks_like_ipv4_suffix(suffix) {
                return false;
            }
        } else if seg.contains(':') {
            return false;
        }
    }
    true
}

fn looks_like_domain_suffix(suffix: &str) -> bool {
    if let Some(dot_pos) = suffix.find('.') {
        let after_dot = &suffix[dot_pos + 1..];
        if after_dot
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
        {
            return true;
        }
    }
    false
}

fn looks_like_user_at_host_port(key_lower: &str, delim: u8, sep: usize, v_start: usize) -> bool {
    if delim != b':' || sep + 1 != v_start || key_lower.contains('/') {
        return false;
    }
    if let Some((_, suffix)) = key_lower.split_once('@') {
        if looks_like_ipv4_suffix(suffix) {
            return true;
        }
        if suffix.len() >= 3
            && suffix
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphabetic)
        {
            return true;
        }
    }
    false
}

fn is_system_error_kv_skip_line(line: &str) -> bool {
    if starts_with_ascii_ci(line.trim_start().as_bytes(), b"[notice] ") {
        return true;
    }
    let bytes = line.as_bytes();
    let n = bytes.len();
    if n < 3 {
        return false;
    }
    let limit = n - 1;
    let mut i = 0;

    while i < limit {
        let b0 = bytes[i];
        if b0 < b'A' {
            i += 1;
            continue;
        }
        if b0 == b'[' {
            if has_cpp_bracket_error_tag_at(line, bytes, i)
                || starts_with_ascii_ci(&bytes[i..], b"[siftrun]")
            {
                return true;
            }
            i += 1;
            continue;
        }

        let rest = &bytes[i..];
        let b1 = bytes[i + 1];
        match (b0 | 0x20, b1 | 0x20) {
            (b'b', b'u') => {
                if starts_with_ascii_ci(rest, b"bus error") {
                    return true;
                }
            }
            (b'c', b'a') => {
                if starts_with_ascii_ci(rest, b"cancelled at") {
                    return true;
                }
            }
            (b'c', b'h') => {
                if starts_with_ascii_ci(rest, b"childfailederror") {
                    return true;
                }
            }
            (b'c', b'm') => {
                if starts_with_ascii_ci(rest, b"cmake error") {
                    return true;
                }
            }
            (b'c', b'o') => {
                if starts_with_ascii_ci(rest, b"collective operation timeout") {
                    return true;
                }
            }
            (b'c', b'u') => {
                if (i == 0 || bytes[i - 1].is_ascii_whitespace()) && is_curl_error_bytes(rest) {
                    return true;
                }
            }
            (b'd', b'u') => {
                if starts_with_ascii_ci(rest, b"due to time limit")
                    || starts_with_ascii_ci(rest, b"due to preemption")
                    || starts_with_ascii_ci(rest, b"due to node failure")
                {
                    return true;
                }
            }
            (b'h', b'y') => {
                if starts_with_ascii_ci(rest, b"hydra_full_error=1") {
                    return true;
                }
            }
            (b'm', b'a') => {
                if (i == 0 || bytes[i - 1].is_ascii_whitespace()) && is_gnu_make_fatal_prefix(rest)
                {
                    return true;
                }
            }
            (b'n', b'c') => {
                if starts_with_ascii_ci(rest, b"nccl ") {
                    let tail = &rest[5..];
                    if starts_with_ascii_ci(tail, b"communicator")
                        || starts_with_ascii_ci(tail, b"error")
                        || starts_with_ascii_ci(tail, b"unhandled")
                        || starts_with_ascii_ci(tail, b"internal error")
                        || starts_with_ascii_ci(tail, b"system error")
                        || starts_with_ascii_ci(tail, b"remote error")
                    {
                        return true;
                    }
                }
            }
            (b'o', b'o') => {
                if starts_with_ascii_ci(rest, b"oom_kill")
                    || starts_with_ascii_ci(rest, b"oom killed")
                    || starts_with_ascii_ci(rest, b"oom-killer")
                {
                    return true;
                }
            }
            (b'o', b'u') => {
                if starts_with_ascii_ci(rest, b"out of memory")
                    || starts_with_ascii_ci(rest, b"outofmemoryerror")
                {
                    return true;
                }
            }
            (b'p', b'a') => {
                if starts_with_ascii_ci(rest, b"panicked at") {
                    return true;
                }
            }
            (b'p', b'r') => {
                if starts_with_ascii_ci(rest, b"processgroupnccl") {
                    return true;
                }
            }
            (b'r', b'u') => {
                if starts_with_ascii_ci(rest, b"runtimeerror:") {
                    return true;
                }
            }
            (b's', b'e') => {
                if starts_with_ascii_ci(rest, b"segmentation fault") {
                    return true;
                }
            }
            (b's', b'l') => {
                if starts_with_ascii_ci(rest, b"slurmstepd:") {
                    return true;
                }
            }
            (b's', b'r') => {
                if starts_with_ascii_ci(rest, b"srun: error") {
                    return true;
                }
            }
            (b't', b'o') => {
                if starts_with_ascii_ci(rest, b"torch.distributed.elastic") {
                    return true;
                }
            }
            (b't', b'r') => {
                if starts_with_ascii_ci(rest, b"traceback (most recent call last):") {
                    return true;
                }
            }
            (b'w', b'a') => {
                if starts_with_ascii_ci(rest, b"watchdog caught") {
                    return true;
                }
            }
            (b'w', b'o') if starts_with_ascii_ci(rest, b"worknccl(") => {
                return true;
            }
            _ => {}
        }
        i += 1;
    }

    false
}

fn is_gnu_make_fatal_prefix(rest: &[u8]) -> bool {
    if !starts_with_ascii_ci(rest, b"make") {
        return false;
    }
    let tail = &rest[4..];
    if tail.starts_with(b": *** ") {
        return true;
    }
    if tail.first() != Some(&b'[') {
        return false;
    }
    let mut j = 1;
    while j < tail.len() && tail[j].is_ascii_digit() {
        j += 1;
    }
    j > 1 && tail[j..].starts_with(b"]: *** ")
}

fn has_cpp_bracket_error_tag_at(line: &str, bytes: &[u8], idx: usize) -> bool {
    if idx + 2 >= bytes.len() || !matches!(bytes[idx + 1], b'E' | b'F') {
        return false;
    }
    let next = bytes[idx + 2];
    if (next == b' ' || next.is_ascii_digit())
        && let Some(close_rel) = line[idx..].find(']')
    {
        let inner = &bytes[idx + 1..idx + close_rel];
        return contains_ascii_ci(inner, b".cpp:")
            || contains_ascii_ci(inner, b".cc:")
            || contains_ascii_ci(inner, b".cu:")
            || contains_ascii_ci(inner, b".h:")
            || contains_ascii_ci(inner, b".hpp:")
            || contains_ascii_ci(inner, b".c:");
    }
    false
}

fn scan_thousands_grouped_number_prefix(bytes: &[u8]) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0usize;
    if matches!(bytes[i], b'+' | b'-') {
        i += 1;
        if i >= bytes.len() {
            return None;
        }
    }
    let lead_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let lead_digits = i - lead_start;
    if !(1..=3).contains(&lead_digits) || i >= bytes.len() || bytes[i] != b',' {
        return None;
    }
    let mut group_count = 0usize;
    while i < bytes.len() && bytes[i] == b',' {
        if i + 3 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit()
        {
            if i + 4 < bytes.len() && bytes[i + 4].is_ascii_digit() {
                return None;
            }
            i += 4;
            group_count += 1;
        } else if i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            return None;
        } else {
            break;
        }
    }
    if group_count == 0 {
        return None;
    }
    if i < bytes.len() && bytes[i] == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    Some(i)
}

fn scan_metric_number_prefix(bytes: &[u8]) -> Option<(usize, bool)> {
    if let Some(len) = scan_thousands_grouped_number_prefix(bytes) {
        return Some((len, true));
    }
    scan_finite_f64_prefix(bytes).map(|len| (len, false))
}

fn parse_metric_number_str(num_str: &str, has_commas: bool) -> Option<f64> {
    if !has_commas {
        return num_str.parse::<f64>().ok().filter(|v| v.is_finite());
    }
    if num_str.len() <= 64 {
        let mut buf = [0u8; 64];
        let mut out_len = 0usize;
        for &b in num_str.as_bytes() {
            if b != b',' {
                buf[out_len] = b;
                out_len += 1;
            }
        }
        let cleaned = std::str::from_utf8(&buf[..out_len]).ok()?;
        cleaned.parse::<f64>().ok().filter(|v| v.is_finite())
    } else {
        let cleaned: String = num_str.chars().filter(|&ch| ch != ',').collect();
        cleaned.parse::<f64>().ok().filter(|v| v.is_finite())
    }
}

fn scan_value_token_end(bytes: &[u8], start: usize) -> usize {
    let mut i = if let Some(num_len) = scan_thousands_grouped_number_prefix(&bytes[start..]) {
        start + num_len
    } else {
        start
    };
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || matches!(b, b',' | b';' | b'|' | b')' | b']' | b'}') {
            break;
        }
        i += 1;
    }
    i
}

fn trim_value_punctuation(token: &str) -> &str {
    let trimmed = token.trim_matches(['"', '\'', '(', '[']);
    trimmed.trim_end_matches([',', ';', ')', ']', '}', '.', ':'])
}

fn looks_like_filename_key(key: &str) -> bool {
    let Some(dot_pos) = key.rfind('.') else {
        return false;
    };
    let ext = &key.as_bytes()[dot_pos..];
    let exts: [&[u8]; 41] = [
        b".py",
        b".rs",
        b".c",
        b".cc",
        b".cpp",
        b".cxx",
        b".h",
        b".hh",
        b".hpp",
        b".hxx",
        b".cu",
        b".cuh",
        b".sh",
        b".json",
        b".toml",
        b".yaml",
        b".yml",
        b".log",
        b".txt",
        b".md",
        b".so",
        b".dll",
        b".dylib",
        b".go",
        b".java",
        b".js",
        b".ts",
        b".pt",
        b".pth",
        b".ckpt",
        b".safetensors",
        b".bin",
        b".onnx",
        b".parquet",
        b".csv",
        b".tsv",
        b".cfg",
        b".ini",
        b".conf",
        b".out",
        b".err",
    ];
    exts.iter().any(|cand| ext.eq_ignore_ascii_case(cand))
}

fn looks_like_error_key(key: &str) -> bool {
    let bytes = key.as_bytes();
    (bytes.len() >= 5 && bytes[bytes.len() - 5..].eq_ignore_ascii_case(b"error"))
        || (bytes.len() >= 9 && bytes[bytes.len() - 9..].eq_ignore_ascii_case(b"exception"))
}

fn parse_unit_suffix(suffix: &str) -> Option<&'static str> {
    match suffix {
        "%" => Some("%"),
        "dB" => Some("dB"),
        "ms" => Some("ms"),
        "us" | "\u{00B5}s" | "\u{03BC}s" => Some("us"),
        "ns" => Some("ns"),
        "s" => Some("s"),
        "KB" => Some("KB"),
        "MB" => Some("MB"),
        "GB" => Some("GB"),
        "TB" => Some("TB"),
        "KiB" => Some("KiB"),
        "MiB" => Some("MiB"),
        "GiB" => Some("GiB"),
        "TiB" => Some("TiB"),
        "fps" | "FPS" => Some("fps"),
        "it/s" => Some("it/s"),
        "img/s" => Some("img/s"),
        "samples/s" => Some("samples/s"),
        "examples/s" => Some("examples/s"),
        "steps/s" => Some("steps/s"),
        "tok/s" => Some("tok/s"),
        "tokens/s" => Some("tokens/s"),
        "req/s" | "requests/s" | "reqs/s" => Some("req/s"),
        "GB/s" => Some("GB/s"),
        "MB/s" => Some("MB/s"),
        "TFLOPS" => Some("TFLOPS"),
        "GFLOPS" => Some("GFLOPS"),
        "MFLOPS" => Some("MFLOPS"),
        "FLOPS" => Some("FLOPS"),
        "Hz" => Some("Hz"),
        "kHz" => Some("kHz"),
        "MHz" => Some("MHz"),
        "GHz" => Some("GHz"),
        "W" => Some("W"),
        _ => None,
    }
}

fn parse_spaced_scientific_unit(token: &str) -> Option<&'static str> {
    match token {
        "s" => return Some("s"),
        "W" => return Some("W"),
        "ns" => return Some("ns"),
        "us" | "\u{00B5}s" | "\u{03BC}s" => return Some("us"),
        "ms" => return Some("ms"),
        "Hz" => return Some("Hz"),
        "kHz" => return Some("kHz"),
        _ => {}
    }
    if token.len() < 2 || token.len() > 16 || !token.is_ascii() {
        return None;
    }
    if token.eq_ignore_ascii_case("db") {
        Some("dB")
    } else if token.eq_ignore_ascii_case("kb") {
        Some("KB")
    } else if token.eq_ignore_ascii_case("kib") {
        Some("KiB")
    } else if token.eq_ignore_ascii_case("mb") {
        Some("MB")
    } else if token.eq_ignore_ascii_case("mib") {
        Some("MiB")
    } else if token.eq_ignore_ascii_case("gb") {
        Some("GB")
    } else if token.eq_ignore_ascii_case("gib") {
        Some("GiB")
    } else if token.eq_ignore_ascii_case("tb") {
        Some("TB")
    } else if token.eq_ignore_ascii_case("tib") {
        Some("TiB")
    } else if token.eq_ignore_ascii_case("samples/s") {
        Some("samples/s")
    } else if token.eq_ignore_ascii_case("tokens/s") {
        Some("tokens/s")
    } else if token.eq_ignore_ascii_case("tok/s") {
        Some("tok/s")
    } else if token.eq_ignore_ascii_case("req/s")
        || token.eq_ignore_ascii_case("requests/s")
        || token.eq_ignore_ascii_case("reqs/s")
    {
        Some("req/s")
    } else if token.eq_ignore_ascii_case("it/s") {
        Some("it/s")
    } else if token.eq_ignore_ascii_case("img/s") {
        Some("img/s")
    } else if token.eq_ignore_ascii_case("examples/s") {
        Some("examples/s")
    } else if token.eq_ignore_ascii_case("steps/s") {
        Some("steps/s")
    } else if token.eq_ignore_ascii_case("fps") {
        Some("fps")
    } else if token.eq_ignore_ascii_case("gb/s") {
        Some("GB/s")
    } else if token.eq_ignore_ascii_case("mb/s") {
        Some("MB/s")
    } else if token.eq_ignore_ascii_case("tflops") {
        Some("TFLOPS")
    } else if token.eq_ignore_ascii_case("gflops") {
        Some("GFLOPS")
    } else if token.eq_ignore_ascii_case("mflops") {
        Some("MFLOPS")
    } else if token.eq_ignore_ascii_case("flops") {
        Some("FLOPS")
    } else if token.eq_ignore_ascii_case("mhz") {
        Some("MHz")
    } else if token.eq_ignore_ascii_case("ghz") {
        Some("GHz")
    } else {
        None
    }
}

fn parse_scientific_unit(
    suffix: &str,
    has_space: bool,
    num_has_decimal: bool,
) -> Option<&'static str> {
    if has_space {
        if suffix == "%" {
            return Some("%");
        }
        return parse_spaced_scientific_unit(suffix);
    }
    if let Some(unit) = parse_unit_suffix(suffix) {
        return Some(unit);
    }
    if num_has_decimal && suffix.eq_ignore_ascii_case("db") {
        return Some("dB");
    }
    None
}

fn try_consume_spaced_unit(
    line: &str,
    bytes: &[u8],
    val_end: usize,
) -> Option<(&'static str, usize)> {
    let n = bytes.len();
    if val_end >= n || !matches!(bytes[val_end], b' ' | b'\t') {
        return None;
    }
    let unit_start = skip_ascii_hspaces(bytes, val_end);
    if unit_start >= n {
        return None;
    }
    let unit_end = scan_value_token_end(bytes, unit_start);
    if unit_end <= unit_start {
        return None;
    }
    let unit_raw = &line[unit_start..unit_end];
    let unit_clean = unit_raw.trim_end_matches('.');
    let unit = parse_spaced_scientific_unit(unit_clean)?;
    let next_non_ws = skip_ascii_hspaces(bytes, unit_end);
    if next_non_ws < n && matches!(bytes[next_non_ws], b'=' | b':') {
        return None;
    }
    Some((unit, unit_end))
}

fn try_parse_kv_fraction_percent(
    line: &str,
    bytes: &[u8],
    v_start: usize,
) -> Option<(ParsedValue, usize)> {
    let n = bytes.len();
    let mut num_end = v_start;
    while num_end < n && bytes[num_end].is_ascii_digit() {
        num_end += 1;
    }
    if num_end == v_start || num_end >= n || bytes[num_end] != b'/' {
        return None;
    }
    let den_start = num_end + 1;
    let mut den_end = den_start;
    while den_end < n && bytes[den_end].is_ascii_digit() {
        den_end += 1;
    }
    if den_end == den_start {
        return None;
    }
    let denominator = line[den_start..den_end].parse::<u64>().ok()?;
    if denominator == 0 {
        return None;
    }

    let paren_pos = skip_ascii_hspaces(bytes, den_end);
    if paren_pos >= n || bytes[paren_pos] != b'(' {
        return None;
    }
    let pct_start = skip_ascii_hspaces(bytes, paren_pos + 1);
    let pct_len = scan_finite_f64_prefix(&bytes[pct_start..])?;
    let pct_sign = pct_start + pct_len;
    if pct_sign + 1 >= n || bytes[pct_sign] != b'%' || bytes[pct_sign + 1] != b')' {
        return None;
    }
    let value = line[pct_start..pct_sign].parse::<f64>().ok()?;
    if !value.is_finite() || value < 0.0 {
        return None;
    }

    Some((
        ParsedValue::Finite {
            value,
            unit: Some("%"),
        },
        pct_sign + 2,
    ))
}

fn find_pm_separator(s: &str) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if bytes[i] == 0xC2 && i + 1 < n && bytes[i + 1] == 0xB1 {
            return Some((i, 2));
        }
        if bytes[i] == b'+' {
            if i + 2 < n && bytes[i + 1] == b'/' && bytes[i + 2] == b'-' {
                return Some((i, 3));
            }
            if i + 1 < n && bytes[i + 1] == b'-' {
                return Some((i, 2));
            }
        }
        i += 1;
    }
    None
}

fn starts_with_pm_separator(bytes: &[u8], idx: usize) -> Option<usize> {
    let n = bytes.len();
    if idx + 1 < n && bytes[idx] == 0xC2 && bytes[idx + 1] == 0xB1 {
        return Some(2);
    }
    if idx + 2 < n && bytes[idx] == b'+' && bytes[idx + 1] == b'/' && bytes[idx + 2] == b'-' {
        return Some(3);
    }
    if idx + 1 < n && bytes[idx] == b'+' && bytes[idx + 1] == b'-' {
        return Some(2);
    }
    None
}

fn ends_with_pm_separator(slice: &str) -> bool {
    slice.ends_with('±') || slice.ends_with("+/-") || slice.ends_with("+-")
}

fn try_extend_kv_pm_span(line: &str, bytes: &[u8], v_start: usize, v_end: usize) -> Option<usize> {
    let n = bytes.len();
    let std_start = if ends_with_pm_separator(&line[v_start..v_end]) {
        skip_ascii_hspaces(bytes, v_end)
    } else {
        let sep_pos = skip_ascii_hspaces(bytes, v_end);
        let sep_len = starts_with_pm_separator(bytes, sep_pos)?;
        skip_ascii_hspaces(bytes, sep_pos + sep_len)
    };
    if std_start >= n {
        return None;
    }
    let mut pm_end = scan_value_token_end(bytes, std_start);
    if pm_end <= std_start {
        return None;
    }
    let after_std = skip_ascii_hspaces(bytes, pm_end);
    if after_std < n && after_std > pm_end {
        let unit_end = scan_value_token_end(bytes, after_std);
        if unit_end > after_std {
            let unit_cand = trim_value_punctuation(&line[after_std..unit_end]);
            let next_non_ws = skip_ascii_hspaces(bytes, unit_end);
            let followed_by_kv_sep = next_non_ws < n && matches!(bytes[next_non_ws], b'=' | b':');
            if !followed_by_kv_sep && parse_scientific_unit(unit_cand, true, false).is_some() {
                pm_end = unit_end;
            }
        }
    }
    Some(pm_end)
}

fn parse_metric_value(raw: &str) -> Option<ParsedValue> {
    let token = raw.trim();
    let bytes = token.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if let Some(special) = parse_special_float(token) {
        return Some(ParsedValue::Special(special));
    }

    let (num_end, num_has_commas) = scan_metric_number_prefix(bytes)?;
    let num_str = &token[..num_end];
    let rest = &token[num_end..];
    if rest.is_empty() {
        let value = parse_metric_number_str(num_str, num_has_commas)?;
        return Some(ParsedValue::Finite { value, unit: None });
    }
    let num_has_decimal = num_str.contains('.');
    if let Some(unit) = parse_scientific_unit(rest, false, num_has_decimal) {
        let value = parse_metric_number_str(num_str, num_has_commas)?;
        return Some(ParsedValue::Finite {
            value,
            unit: Some(unit),
        });
    }
    let rest_trimmed = rest.trim_start_matches([' ', '\t']);
    if rest_trimmed.len() < rest.len()
        && let Some(unit) = parse_spaced_scientific_unit(rest_trimmed)
    {
        let value = parse_metric_number_str(num_str, num_has_commas)?;
        return Some(ParsedValue::Finite {
            value,
            unit: Some(unit),
        });
    }

    let (sep_pos, sep_len) = find_pm_separator(rest)?;
    let before_sep = rest[..sep_pos].trim_matches([' ', '\t']);
    let unit1 = if before_sep.is_empty() {
        None
    } else {
        Some(parse_scientific_unit(before_sep, false, num_has_decimal)?)
    };

    let after_sep = rest[sep_pos + sep_len..].trim_start_matches([' ', '\t']);
    let after_bytes = after_sep.as_bytes();
    if after_bytes.is_empty() || matches!(after_bytes[0], b'+' | b'-') {
        return None;
    }

    let (std_end, std_has_commas) = scan_metric_number_prefix(after_bytes)?;
    let std_str = &after_sep[..std_end];
    let std_val = parse_metric_number_str(std_str, std_has_commas)?;
    if std_val < 0.0 {
        return None;
    }

    let std_rest_raw = &after_sep[std_end..];
    let std_rest = std_rest_raw.trim_matches([' ', '\t']);
    let std_had_space = std_rest_raw.len() > std_rest.len();
    let unit2 = if std_rest.is_empty() {
        None
    } else {
        Some(parse_scientific_unit(
            std_rest,
            std_had_space,
            std_str.contains('.'),
        )?)
    };

    let value = parse_metric_number_str(num_str, num_has_commas)?;
    Some(ParsedValue::Finite {
        value,
        unit: unit1.or(unit2),
    })
}

fn parse_special_float(token: &str) -> Option<MetricSpecialValue> {
    let bytes = token.as_bytes();
    if bytes.len() < 3 || bytes.len() > 9 {
        return None;
    }
    let first = bytes[0];
    if !matches!(first, b'n' | b'N' | b'i' | b'I' | b'+' | b'-') {
        return None;
    }
    if bytes.eq_ignore_ascii_case(b"nan")
        || bytes.eq_ignore_ascii_case(b"+nan")
        || bytes.eq_ignore_ascii_case(b"-nan")
    {
        return Some(MetricSpecialValue::Nan);
    }
    if bytes.eq_ignore_ascii_case(b"inf")
        || bytes.eq_ignore_ascii_case(b"+inf")
        || bytes.eq_ignore_ascii_case(b"infinity")
        || bytes.eq_ignore_ascii_case(b"+infinity")
    {
        return Some(MetricSpecialValue::PosInf);
    }
    if bytes.eq_ignore_ascii_case(b"-inf") || bytes.eq_ignore_ascii_case(b"-infinity") {
        return Some(MetricSpecialValue::NegInf);
    }
    None
}

fn scan_finite_f64_prefix(bytes: &[u8]) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0;
    if matches!(bytes[i], b'+' | b'-') {
        i += 1;
        if i >= bytes.len() {
            return None;
        }
    }
    if !bytes[i].is_ascii_digit() && bytes[i] != b'.' {
        return None;
    }
    let mut digits_before = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        digits_before += 1;
        i += 1;
    }
    let mut digits_after = 0usize;
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            digits_after += 1;
            i += 1;
        }
    }
    if digits_before == 0 && digits_after == 0 {
        return None;
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        let mut exp_i = i + 1;
        if exp_i < bytes.len() && matches!(bytes[exp_i], b'+' | b'-') {
            exp_i += 1;
        }
        let mut exp_digits = 0usize;
        while exp_i < bytes.len() && bytes[exp_i].is_ascii_digit() {
            exp_digits += 1;
            exp_i += 1;
        }
        if exp_digits > 0 {
            i = exp_i;
        }
    }
    Some(i)
}

fn parse_strict_finite_f64(token: &str) -> Option<f64> {
    let bytes = token.as_bytes();
    let end = scan_finite_f64_prefix(bytes)?;
    if end != bytes.len() {
        return None;
    }
    let parsed = token.parse::<f64>().ok()?;
    if parsed.is_finite() {
        Some(parsed)
    } else {
        None
    }
}

fn is_step_key(key: &str) -> bool {
    matches!(key, "step" | "global_step" | "iter" | "iteration")
}

fn is_epoch_key(key: &str) -> bool {
    key == "epoch"
}

fn has_progress_bar_marker(line: &str) -> bool {
    matches_progress_bar(line, false)
}

fn is_incomplete_progress_bar_line(line: &str) -> bool {
    matches_progress_bar(line, true)
}

fn matches_progress_bar(line: &str, incomplete_only: bool) -> bool {
    let bytes = line.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = line[search_from..].find("%|") {
        let pct_pos = search_from + rel;
        let bar_start = pct_pos + 2;
        if let Some(bar_rel_end) = line[bar_start..].find('|') {
            let bar_body = &line[bar_start..bar_start + bar_rel_end];
            if !bar_body.is_empty() && bar_body.chars().all(is_progress_bar_body_char) {
                let mut d_start = pct_pos;
                while d_start > 0 && bytes[d_start - 1].is_ascii_digit() {
                    d_start -= 1;
                }
                let boundary_ok = d_start == 0
                    || matches!(bytes[d_start - 1], b' ' | b'\t' | b':' | b'[' | b'(' | b'|');
                if boundary_ok
                    && d_start < pct_pos
                    && let Ok(pct) = line[d_start..pct_pos].parse::<u32>()
                    && if incomplete_only {
                        pct < 100
                    } else {
                        pct <= 100
                    }
                {
                    return true;
                }
            }
        }
        search_from = bar_start;
    }
    false
}

fn is_progress_bar_body_char(ch: char) -> bool {
    matches!(
        ch,
        ' ' | '#' | '=' | '-' | '>' | '_' | '.' | '\u{2501}' | '\u{2580}'..='\u{259F}'
    )
}

fn is_indexed_system_key(key: &str) -> bool {
    for prefix in [
        "rank", "gpu", "node", "worker", "cpu", "cuda", "task", "job",
    ] {
        if let Some(rest) = key.strip_prefix(prefix)
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

const IGNORED_KEYS: &[&str] = &[
    "addr",
    "batch",
    "batch_idx",
    "batch_size",
    "characters",
    "chunk_id",
    "code",
    "col",
    "column",
    "comm_id",
    "commid",
    "config_version",
    "consumed_samples",
    "cpu",
    "created_at",
    "critical",
    "cuda",
    "debug",
    "device",
    "device_id",
    "elapsed_time_per_iteration",
    "envelope_version",
    "errno",
    "error",
    "event",
    "event_type",
    "exit_code",
    "exitcode",
    "exp_id",
    "fatal",
    "fd",
    "file",
    "gid",
    "global_batch_size",
    "global_rank",
    "gpu",
    "gpu_id",
    "gpuid",
    "gradient_accumulation_steps",
    "group_rank",
    "host",
    "http",
    "https",
    "id",
    "info",
    "ip",
    "job",
    "job_id",
    "jobid",
    "level",
    "line",
    "local_rank",
    "local_world_size",
    "master_addr",
    "master_port",
    "max_steps",
    "message",
    "micro_batch_size",
    "msg",
    "ngpus",
    "nnodes",
    "node",
    "node_id",
    "node_rank",
    "nodeid",
    "note",
    "notice",
    "ntasks",
    "num_epochs",
    "num_examples",
    "num_gpus",
    "num_steps",
    "num_workers",
    "op_type",
    "optype",
    "pgid",
    "phase",
    "pid",
    "port",
    "ppid",
    "proc_id",
    "procid",
    "qsize",
    "queue",
    "queue_len",
    "queue_size",
    "rank",
    "rdzv_id",
    "request_id",
    "return_code",
    "returncode",
    "schema_version",
    "seed",
    "seq",
    "seq_id",
    "seq_num",
    "seqid",
    "seqnum",
    "sid",
    "signal",
    "size",
    "sock",
    "socket",
    "split",
    "stage",
    "status",
    "stderr",
    "stdout",
    "step_id",
    "stepid",
    "task",
    "task_id",
    "taskid",
    "thread",
    "thread_id",
    "tick",
    "tid",
    "time",
    "time_ms",
    "timestamp",
    "total_epochs",
    "total_optimization_steps",
    "total_steps",
    "trace",
    "trainable_parameters",
    "ts",
    "uid",
    "updated_at",
    "v_num",
    "vocab_size",
    "warn",
    "warning",
    "worker",
    "worker_id",
    "workspace_id",
    "world_size",
];

fn is_truncated_ignored_key_suffix(key: &str) -> bool {
    IGNORED_KEYS
        .iter()
        .any(|ignored| ignored.len() > key.len() && ignored.ends_with(key))
}

fn is_ignored_key(key: &str) -> bool {
    if key.len() < 2
        || key.starts_with("slurm_")
        || key.starts_with("nccl_")
        || key.starts_with("omp_")
        || is_indexed_system_key(key)
    {
        return true;
    }
    IGNORED_KEYS.binary_search(&key).is_ok()
}

#[cfg(test)]
mod unit_tests {
    use std::borrow::Cow;
    use std::error::Error;

    use siftrun_core::MetricSpecialValue;

    use super::{
        IGNORED_KEYS, extract_metrics, has_progress_bar_marker, try_extract_quoted_kv_line,
        unwrap_scalar_tensor_wrappers,
    };

    fn approx_eq(actual: f64, expected: f64, tol: f64) -> bool {
        (actual - expected).abs() <= tol
    }

    #[test]
    fn ignored_keys_table_is_strictly_sorted() {
        for pair in IGNORED_KEYS.windows(2) {
            assert!(
                pair[0] < pair[1],
                "IGNORED_KEYS out of order: {} >= {}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn detects_progress_bar_markers_including_100_percent_and_prevents_pipe_kv_hijack()
    -> Result<(), Box<dyn Error>> {
        let line = "Epoch 2: 100%|####################| 2500/2500 [00:02<00:00, val_acc=91.42%]"
            .to_owned();
        assert!(has_progress_bar_marker(&line));

        let metrics = extract_metrics(&[line]);
        assert_eq!(metrics.len(), 1);
        let val_acc = metrics
            .iter()
            .find(|m| m.name == "val_acc")
            .ok_or("missing val_acc from 100% tqdm line")?;
        assert_eq!(val_acc.epoch, Some(2));
        assert_eq!(val_acc.unit.as_deref(), Some("%"));
        assert!(approx_eq(val_acc.value_f64.ok_or("finite")?, 91.42, 1e-6));
        assert!(!metrics.iter().any(|m| m.name == "epoch_2"));
        Ok(())
    }

    #[test]
    fn extracts_stable_baselines3_hierarchical_kv_table_and_resets_on_dash_border()
    -> Result<(), Box<dyn Error>> {
        let lines: Vec<String> = vec![
            "---------------------------------",
            "| rollout/           |          |",
            "|    ep_len_mean     | 200      |",
            "|    ep_rew_mean     | 185.4    |",
            "| time/              |          |",
            "|    fps             | 412      |",
            "|    total_timesteps | 50000    |",
            "| train/             |          |",
            "|    approx_kl       | 0.0124   |",
            "|    loss            | 0.482    |",
            "|    value_loss      | 1.23     |",
            "---------------------------------",
            "| stray_key          | 999      |",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let metrics = extract_metrics(&lines);
        let expected = [
            ("rollout/ep_len_mean", 200.0),
            ("rollout/ep_rew_mean", 185.4),
            ("time/fps", 412.0),
            ("time/total_timesteps", 50000.0),
            ("train/approx_kl", 0.0124),
            ("train/loss", 0.482),
            ("train/value_loss", 1.23),
        ];

        assert_eq!(metrics.len(), expected.len());
        for (name, val) in expected {
            let m = metrics
                .iter()
                .find(|m| m.name == name)
                .ok_or_else(|| format!("missing SB3 metric {name}"))?;
            assert!(approx_eq(m.value_f64.ok_or("finite")?, val, 1e-6));
        }
        assert!(!metrics.iter().any(|m| m.name.contains("stray_key")));
        Ok(())
    }

    #[test]
    fn extracts_fairseq_pipe_space_metrics_and_rejects_arbitrary_pipe_prose()
    -> Result<(), Box<dyn Error>> {
        let lines = vec![
            "2026-01-01 12:00:00 | INFO | valid | epoch 003 | valid on 'valid' subset | loss 4.123 | nll_loss 3.851 | ppl 14.42 | bleu 34.81".to_owned(),
            "2026-01-01 12:00:05 | INFO | server | workers 8 | port 8080 | queue 12".to_owned(),
            "INFO | note | loss 1.23 | arbitrary single metric without coord".to_owned(),
        ];

        let metrics = extract_metrics(&lines);
        let expected = [
            ("loss", 4.123),
            ("nll_loss", 3.851),
            ("ppl", 14.42),
            ("bleu", 34.81),
        ];

        assert_eq!(metrics.len(), expected.len());
        for (name, val) in expected {
            let m = metrics
                .iter()
                .find(|m| m.name == name)
                .ok_or_else(|| format!("missing fairseq metric {name}"))?;
            assert_eq!(m.epoch, Some(3));
            assert_eq!(m.step, None);
            assert!(approx_eq(m.value_f64.ok_or("finite")?, val, 1e-6));
        }
        Ok(())
    }

    #[test]
    fn extracts_vllm_labeled_unit_colon_metrics_and_rejects_prose() -> Result<(), Box<dyn Error>> {
        let lines: Vec<String> = vec![
            "============ Serving Benchmark Result ============",
            "Benchmark duration (s):                  48.21",
            "Request throughput (req/s):              20.74",
            "Output token throughput (tok/s):         1842.50",
            "Total token throughput (tok/s):          2650.10",
            "Mean TTFT (ms):                          42.15",
            "Median TTFT (ms):                        38.90",
            "P99 TTFT (ms):                           118.40",
            "Mean TPOT (ms):                          12.30",
            "P99 TPOT (ms):                           18.75",
            "Request throughput (requests/s):         21.00",
            "Note (s): 12 items left",
            "Check latency (ms): 42 items remaining",
            "Warning delay (ms): 15.0",
            "2026-01-01 12:00:00 Mean TTFT (ms): 99.9",
            "Download mirror (s): https://example.com/12",
            "Unrecognized counter (widgets): 7",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let metrics = extract_metrics(&lines);
        let expected = [
            ("benchmark_duration", 48.21, "s"),
            ("request_throughput", 20.74, "req/s"),
            ("output_token_throughput", 1842.50, "tok/s"),
            ("total_token_throughput", 2650.10, "tok/s"),
            ("mean_ttft", 42.15, "ms"),
            ("median_ttft", 38.90, "ms"),
            ("p99_ttft", 118.40, "ms"),
            ("mean_tpot", 12.30, "ms"),
            ("p99_tpot", 18.75, "ms"),
            ("request_throughput", 21.00, "req/s"),
        ];

        assert_eq!(metrics.len(), expected.len());
        for (idx, (name, val, unit)) in expected.iter().enumerate() {
            let m = &metrics[idx];
            assert_eq!(m.name, *name);
            assert_eq!(m.unit.as_deref(), Some(*unit));
            assert!(approx_eq(m.value_f64.ok_or("finite")?, *val, 1e-6));
        }
        Ok(())
    }

    #[test]
    fn extracts_ultralytics_yolo_eval_tables_for_detect_and_segment_and_resets_cleanly()
    -> Result<(), Box<dyn Error>> {
        let lines: Vec<String> = vec![
            "Epoch 5/10",
            "                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 4/4 12.3it/s 0.3s",
            "                   all        128        929      0.842      0.791      0.856      0.623",
            "                person        128        254      0.881      0.834      0.892      0.651",
            "         traffic light         14         29      0.712      0.655      0.701      0.412",
            "Results saved to runs/detect/val",
            "                  fake         10         20      0.111      0.222      0.333      0.444",
            "",
            "                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95)      Mask(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 4/4 8.1it/s 0.5s",
            "                   all        128        929      0.842      0.791      0.856      0.623      0.815      0.764      0.821      0.542",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let metrics = extract_metrics(&lines);
        let expected = [
            ("all/p", 0.842),
            ("all/r", 0.791),
            ("all/map50", 0.856),
            ("all/map50_95", 0.623),
            ("person/p", 0.881),
            ("person/r", 0.834),
            ("person/map50", 0.892),
            ("person/map50_95", 0.651),
            ("traffic_light/p", 0.712),
            ("traffic_light/r", 0.655),
            ("traffic_light/map50", 0.701),
            ("traffic_light/map50_95", 0.412),
            ("all/box_p", 0.842),
            ("all/box_r", 0.791),
            ("all/box_map50", 0.856),
            ("all/box_map50_95", 0.623),
            ("all/mask_p", 0.815),
            ("all/mask_r", 0.764),
            ("all/mask_map50", 0.821),
            ("all/mask_map50_95", 0.542),
        ];

        assert_eq!(metrics.len(), expected.len());
        for (name, val) in expected {
            let m = metrics
                .iter()
                .find(|m| m.name == name)
                .ok_or_else(|| format!("missing YOLO metric {name}"))?;
            assert_eq!(m.epoch, Some(5));
            assert!(approx_eq(m.value_f64.ok_or("finite")?, val, 1e-6));
        }
        assert!(!metrics.iter().any(|m| m.name.starts_with("fake/")));
        Ok(())
    }

    #[test]
    fn extracts_quoted_kv_lines_and_rejects_non_metric_literals_and_plain_quoted_numbers()
    -> Result<(), Box<dyn Error>> {
        let lines: Vec<String> = vec![
            "{",
            "  \"eval_loss\": 0.2412,",
            "  \"eval_accuracy\": 0.9185,",
            "  \"eval_f1\": 0.9120,",
            "  \"val/perplexity\": 8.42,",
            "  \"model\": \"llama\",",
            "  \"ok\": true,",
            "  \"id\": \"12345\"",
            "}",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let metrics = extract_metrics(&lines);
        let expected = [
            ("eval_loss", 0.2412),
            ("eval_accuracy", 0.9185),
            ("eval_f1", 0.9120),
            ("val/perplexity", 8.42),
        ];
        assert_eq!(metrics.len(), expected.len());
        for (name, val) in expected {
            let m = metrics
                .iter()
                .find(|m| m.name == name)
                .ok_or_else(|| format!("missing pretty json metric {name}"))?;
            assert!(approx_eq(m.value_f64.ok_or("finite")?, val, 1e-6));
        }

        let acc = try_extract_quoted_kv_line("  \"acc\": \"89.5%\",", Some(3))
            .ok_or("expected quoted percentage metric")?;
        assert_eq!(acc.name, "acc");
        assert_eq!(acc.epoch, Some(3));
        assert_eq!(acc.unit.as_deref(), Some("%"));
        assert!(approx_eq(acc.value_f64.ok_or("finite")?, 89.5, 1e-6));

        let ci = try_extract_quoted_kv_line("  'score': '0.91 ± 0.02'", Some(2))
            .ok_or("expected quoted pm metric")?;
        assert_eq!(ci.name, "score");
        assert_eq!(ci.epoch, Some(2));
        assert!(approx_eq(ci.value_f64.ok_or("finite")?, 0.91, 1e-6));

        let nan_m = try_extract_quoted_kv_line("  \"loss\": \"NaN\",", None)
            .ok_or("expected quoted NaN metric")?;
        assert_eq!(nan_m.special_value, Some(MetricSpecialValue::Nan));
        assert!(nan_m.is_anomaly);

        let inf_m = try_extract_quoted_kv_line("  \"grad_norm\": -Infinity,", None)
            .ok_or("expected unquoted -Infinity metric")?;
        assert_eq!(inf_m.special_value, Some(MetricSpecialValue::NegInf));
        assert!(inf_m.is_anomaly);

        for rejected in [
            "  \"id\": \"12345\",",
            "  \"run_tag\": \"12345\",",
            "  \"version\": \"v1.2\",",
            "  \"model\": \"llama\",",
            "  \"ok\": true,",
            "  \"ok\": false,",
            "  \"flag\": True,",
            "  \"flag\": False,",
            "  \"empty\": null,",
            "  \"empty\": None,",
            "  \"nested\": {",
            "  \"items\": [1, 2, 3],",
            "  \"step\": 100,",
            "  \"epoch\": 2,",
            "  \"eval_loss\": \"0.2412\",",
            "  \"eval_loss\": 0.2412,,",
        ] {
            assert!(
                try_extract_quoted_kv_line(rejected, None).is_none(),
                "expected quoted kv rejection for: {rejected}"
            );
        }
        Ok(())
    }

    #[test]
    fn unwraps_scalar_tensor_numpy_jax_tf_wrappers_and_blocks_non_scalars() {
        assert!(matches!(
            unwrap_scalar_tensor_wrappers("loss=0.25 acc=91.4"),
            Cow::Borrowed("loss=0.25 acc=91.4")
        ));
        assert!(matches!(
            unwrap_scalar_tensor_wrappers("score=foo(3.14) vec=tensor([1.0, 2.0])"),
            Cow::Borrowed("score=foo(3.14) vec=tensor([1.0, 2.0])")
        ));
        assert!(matches!(
            unwrap_scalar_tensor_wrappers("x=my_tensor(3.14) y=foo.tensor(1.5)"),
            Cow::Borrowed("x=my_tensor(3.14) y=foo.tensor(1.5)")
        ));
        assert!(matches!(
            unwrap_scalar_tensor_wrappers(
                "bad=tensor(1.0, 2.0) shape=tf.Tensor(0.95, shape=(2,), dtype=float32)"
            ),
            Cow::Borrowed("bad=tensor(1.0, 2.0) shape=tf.Tensor(0.95, shape=(2,), dtype=float32)")
        ));
        assert!(matches!(
            unwrap_scalar_tensor_wrappers("{\"note\": \"tensor(nan)\"}"),
            Cow::Borrowed("{\"note\": \"tensor(nan)\"}")
        ));

        assert_eq!(
            unwrap_scalar_tensor_wrappers(
                "{'epoch': 2, 'train/loss': tensor(0.3412, device='cuda:0'), 'val/acc': np.float64(89.45)}"
            )
            .as_ref(),
            "{'epoch': 2, 'train/loss': 0.3412, 'val/acc': 89.45}"
        );
        assert_eq!(
            unwrap_scalar_tensor_wrappers(
                "a=torch.tensor(0.15, dtype=torch.float32) b=tensor(0.2815, grad_fn=<MeanBackward0>) c=tf.Tensor(0.95, shape=(), dtype=float32)"
            )
            .as_ref(),
            "a=0.15 b=0.2815 c=0.95"
        );
        assert_eq!(
            unwrap_scalar_tensor_wrappers(
                "a=np.float16(0.5) b=np.float32(1.24) c=np.int32(7) d=np.int64(100) e=numpy.float32(2.5) f=numpy.float64(3.5)"
            )
            .as_ref(),
            "a=0.5 b=1.24 c=7 d=100 e=2.5 f=3.5"
        );
        assert_eq!(
            unwrap_scalar_tensor_wrappers(
                "a=Array(0.4120, dtype=float32) b=DeviceArray(0.88, dtype=float32, weak_type=True) c=jnp.array(0.91)"
            )
            .as_ref(),
            "a=0.4120 b=0.88 c=0.91"
        );
        assert_eq!(
            unwrap_scalar_tensor_wrappers(
                "a=tensor(nan, device='cuda:0') b=tensor(-inf, device='cuda:0') c=np.float32(inf) d=tensor(1., device='cuda:0') e=tensor(.5)"
            )
            .as_ref(),
            "a=NaN b=-inf c=inf d=1.0 e=0.5"
        );
        assert_eq!(
            unwrap_scalar_tensor_wrappers("model's eval_loss: tensor(0.2815, device='cuda:0')")
                .as_ref(),
            "model's eval_loss: 0.2815"
        );
    }

    #[test]
    fn excludes_lightning_v_num_and_curl_error_code_from_extracted_metrics()
    -> Result<(), Box<dyn Error>> {
        let lines = vec![
            "curl: (22) The requested URL returned error: 404".to_owned(),
            "[rank0]: curl: (6) Could not resolve host: datasets.example.invalid".to_owned(),
            "Epoch 4: 100%|██████████| 250/250 [00:42<00:00,  5.92it/s, v_num=0, train_loss=0.312, val_acc=0.924]".to_owned(),
        ];

        let metrics = extract_metrics(&lines);
        assert_eq!(metrics.len(), 2);
        assert!(!metrics.iter().any(|m| m.name == "v_num"));
        assert!(!metrics.iter().any(|m| m.name == "curl"));

        let train_loss = metrics
            .iter()
            .find(|m| m.name == "train_loss")
            .ok_or("missing train_loss metric")?;
        assert_eq!(train_loss.epoch, Some(4));
        assert!(approx_eq(
            train_loss.value_f64.ok_or("finite train_loss")?,
            0.312,
            1e-6
        ));

        let val_acc = metrics
            .iter()
            .find(|m| m.name == "val_acc")
            .ok_or("missing val_acc metric")?;
        assert_eq!(val_acc.epoch, Some(4));
        assert!(approx_eq(
            val_acc.value_f64.ok_or("finite val_acc")?,
            0.924,
            1e-6
        ));
        Ok(())
    }

    #[test]
    fn extracts_3dgs_mnist_fraction_percent_and_spaced_db_units_cleanly()
    -> Result<(), Box<dyn Error>> {
        let lines: Vec<String> = vec![
            "[ITER 7000] Evaluating train: L1 0.0189 PSNR 31.12",
            "[ITER 7000] Evaluating test: L1 0.0234 PSNR 29.85",
            "Test set: Average loss: 0.0412, Accuracy: 9842/10000 (98.42%)",
            "Step 500: SNR = 24.50 dB, SDR = 18.75 dB",
            "Epoch 3/10",
            "Step [50/200]",
            "[ITER 10] Evaluating plan: nothing numeric",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let metrics = extract_metrics(&lines);
        assert_eq!(metrics.len(), 8);

        let expected: [(&str, Option<i64>, f64, Option<&str>); 8] = [
            ("train/l1", Some(7000), 0.0189, None),
            ("train/psnr", Some(7000), 31.12, None),
            ("test/l1", Some(7000), 0.0234, None),
            ("test/psnr", Some(7000), 29.85, None),
            ("loss", None, 0.0412, None),
            ("accuracy", None, 98.42, Some("%")),
            ("snr", Some(500), 24.5, Some("dB")),
            ("sdr", Some(500), 18.75, Some("dB")),
        ];

        for (name, step, val, unit) in expected {
            let m = metrics
                .iter()
                .find(|m| m.name == name && m.step == step)
                .ok_or_else(|| format!("missing expected metric {name} step={step:?}"))?;
            assert_eq!(m.unit.as_deref(), unit);
            assert!(approx_eq(m.value_f64.ok_or("finite")?, val, 1e-6));
        }
        Ok(())
    }
}
