use std::collections::{HashMap, HashSet};

use siftrun_core::{
    ArtifactRef, CompressionStats, ExperimentId, GuardVerdict, LogAndMetricsData, LogChunkRecord,
    LogLineView, LogQueryMode, LogStream, MAX_ENVELOPE_BYTES, MAX_ID_LEN, MetricPointView,
    MetricRecord, truncate_utf8_bytes,
};

pub(crate) const SUMMARY_MAX_METRICS: usize = 12;
pub(crate) const SUMMARY_METRIC_SCAN_LIMIT: u32 = 4_096;
pub(crate) const SUMMARY_CHUNK_SCAN_MIN_LIMIT: u32 = 100;

pub(crate) const SUMMARY_ENVELOPE_FRAME_RESERVE_BYTES: usize = 140 + MAX_ID_LEN;
const SUMMARY_SAFETY_MARGIN_BYTES: usize = 48;
const SUMMARY_MIN_DIAGNOSTIC_LOG_BUDGET_BYTES: usize = 1_400;
const SUMMARY_MIN_FALLBACK_LINE_BYTES: usize = 96;
const SUMMARY_FATAL_LINE_MAX_BYTES: usize = 512;
const SUMMARY_CONTEXT_LINE_MAX_BYTES: usize = 256;
const SUMMARY_MAX_BENIGN_WARNING_LINES: usize = 2;
const SUMMARY_STDOUT_FATAL_CONTEXT_RADIUS: usize = 2;
const BARE_SYNTAX_ERROR_LOOKAHEAD_LINES: usize = 6;
const MAX_FATAL_CONTINUATION_LINES: usize = 12;
const MAX_TEX_ERROR_CONTINUATION_LINES: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum FatalContinuationMode {
    None,
    RustcSpan {
        remaining: usize,
    },
    TexError {
        remaining: usize,
    },
    ExceptionDetail {
        remaining: usize,
        is_validation_error: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SummaryLineTier {
    FatalStderr,
    FatalStdoutOrChunk,
    OtherStderr,
    AnomalyStdout,
    ContextStdout,
    WarningStderr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DistilledPriority {
    ExceptionOrConnector = 0,
    UserFrameFile = 1,
    UserFrameSource = 2,
    InnermostFrameFile = 3,
    CollapseMarker = 4,
    InnermostFrameSource = 5,
    HeaderOrOmission = 6,
    Other = 7,
}

struct DistilledLine {
    view: LogLineView,
    priority: u8,
}

struct FrameGroup {
    lines: Vec<LogLineView>,
    is_library: bool,
    omitted_weight: usize,
}

enum BucketSegment {
    Traceback {
        lines: Vec<LogLineView>,
        had_rank: bool,
    },
    Standalone(LogLineView),
}

enum DedupStreamItem {
    Line(LogLineView),
    CollapseMarker(LogLineView),
}

struct CompactBlockFingerprint {
    has_repeated_marker: bool,
    outermost_frame: Option<String>,
    innermost_frame: Option<String>,
    user_frame_files: Vec<String>,
    fatal_lines: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DedupRecordKind {
    Traceback,
    StandaloneFatal,
    PassThrough,
}

struct DedupRecord {
    kind: DedupRecordKind,
    lines: Vec<LogLineView>,
    dup_count: usize,
    any_rank: bool,
    fingerprint: Option<CompactBlockFingerprint>,
}

pub(crate) struct SummaryAssemblyInput<'a> {
    pub(crate) exp_id: &'a ExperimentId,
    pub(crate) compression: &'a CompressionStats,
    pub(crate) chunks: &'a [LogChunkRecord],
    pub(crate) metric_records: &'a [MetricRecord],
    pub(crate) artifact_ref: Option<&'a ArtifactRef>,
    pub(crate) guard_verdict: Option<&'a GuardVerdict>,
    pub(crate) line_limit: usize,
    pub(crate) metric_limit: usize,
    pub(crate) max_data_bytes: Option<usize>,
}

pub(crate) struct SummaryAssemblyOutput {
    pub(crate) log_lines: Vec<LogLineView>,
    pub(crate) metrics: Vec<MetricPointView>,
    pub(crate) anomalies_detected: usize,
}

pub(crate) fn merge_summary_chunks(
    tail_chunks: Vec<LogChunkRecord>,
    stderr_chunks: Vec<LogChunkRecord>,
) -> Vec<LogChunkRecord> {
    let mut seen: HashSet<(i64, u64)> = HashSet::new();
    let mut merged = Vec::with_capacity(tail_chunks.len() + stderr_chunks.len());
    for chunk in tail_chunks.into_iter().chain(stderr_chunks) {
        if seen.insert((chunk.chunk_id, chunk.seq)) {
            merged.push(chunk);
        }
    }
    merged.sort_by_key(|chunk| (chunk.seq, chunk.chunk_id));
    merged
}

pub(crate) fn assemble_summary(input: SummaryAssemblyInput<'_>) -> SummaryAssemblyOutput {
    let (mut metrics, anomalies_detected) =
        summarize_metrics(input.metric_records, input.metric_limit);
    let tiered_lines = classify_chunk_lines(input.chunks);
    let has_high_priority_diagnostics = !tiered_lines.fatal_stderr.is_empty()
        || !tiered_lines.fatal_stdout_or_chunk.is_empty()
        || !tiered_lines.other_stderr.is_empty();

    let max_data_bytes = input.max_data_bytes.unwrap_or_else(|| {
        MAX_ENVELOPE_BYTES
            .saturating_sub(SUMMARY_ENVELOPE_FRAME_RESERVE_BYTES + SUMMARY_SAFETY_MARGIN_BYTES)
    });
    let diag_log_reserve =
        SUMMARY_MIN_DIAGNOSTIC_LOG_BUDGET_BYTES.min(max_data_bytes.saturating_mul(2) / 3);
    let mut base_bytes = measure_summary_base_bytes(
        input.exp_id,
        input.compression,
        &metrics,
        anomalies_detected,
        input.artifact_ref,
        input.guard_verdict,
    );

    if has_high_priority_diagnostics {
        while max_data_bytes.saturating_sub(base_bytes) < diag_log_reserve {
            let Some(last) = metrics.last() else {
                break;
            };
            if last.is_anomaly && max_data_bytes.saturating_sub(base_bytes) >= 512 {
                break;
            }
            metrics.pop();
            base_bytes = measure_summary_base_bytes(
                input.exp_id,
                input.compression,
                &metrics,
                anomalies_detected,
                input.artifact_ref,
                input.guard_verdict,
            );
        }
    }

    while base_bytes > max_data_bytes {
        if metrics.pop().is_none() {
            break;
        }
        base_bytes = measure_summary_base_bytes(
            input.exp_id,
            input.compression,
            &metrics,
            anomalies_detected,
            input.artifact_ref,
            input.guard_verdict,
        );
    }

    let log_byte_budget = max_data_bytes.saturating_sub(base_bytes);
    let log_lines = select_summary_log_lines(tiered_lines, input.line_limit, log_byte_budget);

    SummaryAssemblyOutput {
        log_lines,
        metrics,
        anomalies_detected,
    }
}

pub(crate) fn summarize_metrics(
    records: &[MetricRecord],
    max_metrics: usize,
) -> (Vec<MetricPointView>, usize) {
    let anomalies_detected = records.iter().filter(|record| record.is_anomaly).count();
    let cap = max_metrics.min(SUMMARY_MAX_METRICS);
    if cap == 0 || records.is_empty() {
        return (Vec::new(), anomalies_detected);
    }

    let mut selected: Vec<&MetricRecord> = Vec::with_capacity(cap);
    let mut selected_ids: HashSet<i64> = HashSet::with_capacity(cap);

    let anomalies: Vec<&MetricRecord> = records.iter().filter(|record| record.is_anomaly).collect();

    if anomalies.len() <= cap {
        for record in anomalies {
            selected_ids.insert(record.metric_id);
            selected.push(record);
        }
    } else {
        let mut seen_anomaly_names: HashSet<&str> = HashSet::new();
        let mut distinct_latest: Vec<&MetricRecord> = Vec::new();
        for record in anomalies.iter().rev() {
            if seen_anomaly_names.insert(record.name.as_str()) {
                distinct_latest.push(*record);
                if distinct_latest.len() >= cap {
                    break;
                }
            }
        }
        distinct_latest.reverse();
        for record in distinct_latest {
            selected_ids.insert(record.metric_id);
            selected.push(record);
        }
        if selected.len() < cap {
            let mut extra: Vec<&MetricRecord> = Vec::new();
            for record in anomalies.iter().rev() {
                if selected.len() + extra.len() >= cap {
                    break;
                }
                if selected_ids.insert(record.metric_id) {
                    extra.push(*record);
                }
            }
            extra.reverse();
            selected.extend(extra);
        }
    }

    let anomaly_count = selected.len();

    let mut latest_by_name: HashMap<&str, &MetricRecord> = HashMap::new();
    if selected.len() < cap {
        for record in records.iter().rev() {
            if latest_by_name.contains_key(record.name.as_str()) {
                continue;
            }
            latest_by_name.insert(record.name.as_str(), record);
            if selected_ids.contains(&record.metric_id) {
                continue;
            }
            selected_ids.insert(record.metric_id);
            selected.push(record);
            if selected.len() >= cap {
                break;
            }
        }
    }

    let latest_end = selected.len();
    if anomaly_count < latest_end {
        selected[anomaly_count..latest_end].sort_by_key(|record| record.metric_id);
    }

    if selected.len() < cap {
        let mut anchored_names: HashSet<&str> = HashSet::with_capacity(latest_by_name.len());
        for record in records {
            if selected.len() >= cap {
                break;
            }
            let Some(&latest) = latest_by_name.get(record.name.as_str()) else {
                continue;
            };
            if anchored_names.contains(record.name.as_str()) {
                continue;
            }
            if selected_ids.contains(&record.metric_id) {
                anchored_names.insert(record.name.as_str());
                continue;
            }
            if metric_observation_differs(record, latest) {
                anchored_names.insert(record.name.as_str());
                selected_ids.insert(record.metric_id);
                selected.push(record);
            }
        }
    }

    if latest_end < selected.len() {
        selected[latest_end..].sort_by_key(|record| record.metric_id);
    }

    let views = selected.into_iter().map(metric_record_to_view).collect();
    (views, anomalies_detected)
}

fn metric_observation_differs(a: &MetricRecord, b: &MetricRecord) -> bool {
    a.step != b.step
        || a.epoch != b.epoch
        || a.special_value != b.special_value
        || a.value_f64.map(f64::to_bits) != b.value_f64.map(f64::to_bits)
}

fn metric_record_to_view(record: &MetricRecord) -> MetricPointView {
    MetricPointView {
        name: record.name.clone(),
        step: record.step,
        epoch: record.epoch,
        value_f64: record.value_f64,
        special_value: record.special_value,
        unit: record.unit.clone(),
        is_anomaly: record.is_anomaly,
    }
}

fn measure_summary_base_bytes(
    exp_id: &ExperimentId,
    compression: &CompressionStats,
    metrics: &[MetricPointView],
    anomalies_detected: usize,
    artifact_ref: Option<&ArtifactRef>,
    guard_verdict: Option<&GuardVerdict>,
) -> usize {
    let skeleton = LogAndMetricsData {
        exp_id: exp_id.clone(),
        mode: LogQueryMode::Summary,
        compression: compression.clone(),
        log_lines: Vec::new(),
        metrics: metrics.to_vec(),
        anomalies_detected,
        artifact_ref: artifact_ref.cloned(),
        artifacts: Vec::new(),
        compare: None,
        guard_verdict: guard_verdict.cloned(),
    };
    serde_json::to_string(&skeleton).map_or(MAX_ENVELOPE_BYTES, |s| s.len())
}

struct TieredSummaryLines {
    fatal_stderr: Vec<LogLineView>,
    fatal_stdout_or_chunk: Vec<LogLineView>,
    other_stderr: Vec<LogLineView>,
    anomaly_stdout: Vec<LogLineView>,
    context_stdout: Vec<LogLineView>,
    warning_stderr: Vec<LogLineView>,
}

struct ParsedChunkLine<'a> {
    text: &'a str,
    is_fatal: bool,
    is_benign_warning: bool,
}

fn compute_stdout_fatal_scope(lines: &[ParsedChunkLine<'_>]) -> Vec<bool> {
    let n = lines.len();
    let mut scope = vec![false; n];
    for (idx, line) in lines.iter().enumerate() {
        if !line.is_fatal {
            continue;
        }
        scope[idx] = true;
        let start = idx.saturating_sub(SUMMARY_STDOUT_FATAL_CONTEXT_RADIUS);
        let end = idx
            .saturating_add(SUMMARY_STDOUT_FATAL_CONTEXT_RADIUS)
            .min(n.saturating_sub(1));
        for (neighbor_idx, slot) in scope.iter_mut().enumerate().take(end + 1).skip(start) {
            if neighbor_idx == idx || !is_repeated_marker_line(lines[neighbor_idx].text) {
                *slot = true;
            }
        }
    }
    scope
}

fn next_line_in_stream<'a>(
    chunks: &'a [LogChunkRecord],
    chunk_idx: usize,
    raw_lines: &[&'a str],
    raw_idx: usize,
) -> Option<&'a str> {
    if let Some(&next) = raw_lines.get(raw_idx + 1) {
        return Some(next);
    }
    let stream = chunks[chunk_idx].stream;
    for later in &chunks[chunk_idx + 1..] {
        if later.stream != stream || later.content_text.is_empty() {
            continue;
        }
        return later.content_text.lines().next();
    }
    None
}

fn is_bare_syntax_error_terminal(line: &str) -> bool {
    let (body, _) = strip_rank_prefix(line);
    if body.starts_with(' ') || body.starts_with('\t') {
        return false;
    }
    let trimmed = body.trim();
    !trimmed.is_empty() && has_error_or_exception_class(trimmed)
}

fn is_bare_syntax_error_bridge(line: &str) -> bool {
    let (body, had_rank) = strip_rank_prefix(line);
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return true;
    }
    if is_caret_line(line) {
        return true;
    }
    body.starts_with("    ") || body.starts_with('\t') || (had_rank && body.starts_with("   "))
}

fn bare_syntax_error_follows(
    chunks: &[LogChunkRecord],
    chunk_idx: usize,
    raw_lines: &[&str],
    raw_idx: usize,
) -> bool {
    let start_line = raw_lines[raw_idx];
    let check_rank = !start_line.trim().is_empty();
    let start_tag = split_rank_prefix(start_line).map(|(tag, _)| tag);
    let stream = chunks[chunk_idx].stream;
    let mut checked = 0usize;

    let check_candidate = |candidate: &str| -> Option<bool> {
        let (body, _) = strip_rank_prefix(candidate);
        if body.trim().is_empty() {
            return None;
        }
        if check_rank {
            let cand_tag = split_rank_prefix(candidate).map(|(tag, _)| tag);
            if !same_rank_context(start_tag, cand_tag) {
                return Some(false);
            }
        }
        if is_bare_syntax_error_terminal(candidate) {
            return Some(true);
        }
        if is_bare_syntax_error_bridge(candidate) {
            return None;
        }
        Some(false)
    };

    for &candidate in raw_lines.iter().skip(raw_idx + 1) {
        if checked >= BARE_SYNTAX_ERROR_LOOKAHEAD_LINES {
            return false;
        }
        checked += 1;
        if let Some(decision) = check_candidate(candidate) {
            return decision;
        }
    }

    for later in &chunks[chunk_idx + 1..] {
        if later.stream != stream || later.content_text.is_empty() {
            continue;
        }
        for candidate in later.content_text.lines() {
            if checked >= BARE_SYNTAX_ERROR_LOOKAHEAD_LINES {
                return false;
            }
            checked += 1;
            if let Some(decision) = check_candidate(candidate) {
                return decision;
            }
        }
    }

    false
}

fn classify_chunk_lines(chunks: &[LogChunkRecord]) -> TieredSummaryLines {
    let mut tiered = TieredSummaryLines {
        fatal_stderr: Vec::new(),
        fatal_stdout_or_chunk: Vec::new(),
        other_stderr: Vec::new(),
        anomaly_stdout: Vec::new(),
        context_stdout: Vec::new(),
        warning_stderr: Vec::new(),
    };

    let mut in_traceback_stdout = false;
    let mut in_traceback_stderr = false;
    let mut fatal_cont_stdout = FatalContinuationMode::None;
    let mut fatal_cont_stderr = FatalContinuationMode::None;

    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        if chunk.content_text.is_empty() {
            continue;
        }
        let raw_lines: Vec<&str> = chunk.content_text.lines().collect();
        let mut parsed_lines: Vec<ParsedChunkLine<'_>> = Vec::new();
        let (in_traceback, fatal_cont) = match chunk.stream {
            LogStream::Stdout => (&mut in_traceback_stdout, &mut fatal_cont_stdout),
            LogStream::Stderr => (&mut in_traceback_stderr, &mut fatal_cont_stderr),
        };
        let mut prev_was_benign_stderr_warning = false;
        let mut prev_was_benign_stderr_chatter = false;
        for (raw_idx, &raw_line) in raw_lines.iter().enumerate() {
            let (body, _) = strip_rank_prefix(raw_line);
            let trimmed = body.trim();
            if trimmed.is_empty() {
                if *in_traceback
                    && !bare_syntax_error_follows(chunks, chunk_idx, &raw_lines, raw_idx)
                {
                    *in_traceback = false;
                }
                *fatal_cont = FatalContinuationMode::None;
                prev_was_benign_stderr_warning = false;
                prev_was_benign_stderr_chatter = false;
                continue;
            }
            let starts_tb = is_traceback_header(raw_line);
            let starts_bare_syntax = !*in_traceback
                && !starts_tb
                && is_python_frame_file_line(raw_line)
                && bare_syntax_error_follows(chunks, chunk_idx, &raw_lines, raw_idx);
            let direct_fatal = is_fatal_diagnostic_line(raw_line);
            let is_fatal = if starts_tb || starts_bare_syntax {
                *in_traceback = true;
                *fatal_cont = FatalContinuationMode::None;
                true
            } else if *in_traceback {
                if is_stack_frame_or_continuation(raw_line)
                    || (is_repeated_marker_line(raw_line)
                        && next_line_in_stream(chunks, chunk_idx, &raw_lines, raw_idx).is_some_and(
                            |next| {
                                !is_traceback_start_header(next)
                                    && (is_stack_frame_or_continuation(next)
                                        || is_fatal_diagnostic_line(next))
                            },
                        ))
                {
                    true
                } else if direct_fatal {
                    *in_traceback = false;
                    *fatal_cont = fatal_continuation_mode_for_header(trimmed);
                    true
                } else {
                    *in_traceback = false;
                    *fatal_cont = FatalContinuationMode::None;
                    false
                }
            } else {
                let next_line = next_line_in_stream(chunks, chunk_idx, &raw_lines, raw_idx);
                let is_cont =
                    advance_fatal_continuation(fatal_cont, body, trimmed, direct_fatal, next_line);
                is_cont || direct_fatal
            };

            let is_anomaly = is_anomaly_diagnostic_line(raw_line);
            let is_benign_warning_direct =
                if chunk.stream == LogStream::Stderr && !is_fatal && !is_anomaly {
                    is_benign_stderr_warning_line(raw_line)
                        || (prev_was_benign_stderr_warning
                            && (is_repeated_marker_line(raw_line)
                                || body.starts_with("  ")
                                || body.starts_with('\t')))
                } else {
                    false
                };
            let is_benign_warning = is_benign_warning_direct
                || (chunk.stream == LogStream::Stderr
                    && !is_fatal
                    && !is_anomaly
                    && (is_benign_stderr_info_or_progress_line(raw_line)
                        || (prev_was_benign_stderr_chatter && is_repeated_marker_line(raw_line))));
            prev_was_benign_stderr_warning = is_benign_warning_direct;
            prev_was_benign_stderr_chatter = is_benign_warning;

            parsed_lines.push(ParsedChunkLine {
                text: raw_line,
                is_fatal,
                is_benign_warning,
            });
        }

        if parsed_lines.is_empty() {
            continue;
        }

        let stdout_scoped_fatal = if chunk.stream == LogStream::Stdout
            && chunk.has_fatal_trace
            && parsed_lines.iter().any(|line| line.is_fatal)
        {
            Some(compute_stdout_fatal_scope(&parsed_lines))
        } else {
            None
        };

        for (idx, line) in parsed_lines.iter().enumerate() {
            let (effective_chunk_fatal, effective_is_fatal) = match stdout_scoped_fatal.as_deref() {
                Some(scope) => (false, scope[idx]),
                None => (chunk.has_fatal_trace, line.is_fatal),
            };
            let tier = classify_line_tier(
                chunk.stream,
                effective_chunk_fatal,
                effective_is_fatal,
                line.is_benign_warning,
                line.text,
            );
            let text = match tier {
                SummaryLineTier::FatalStderr
                | SummaryLineTier::FatalStdoutOrChunk
                | SummaryLineTier::OtherStderr => {
                    truncate_fatal_line_head_tail(line.text, SUMMARY_FATAL_LINE_MAX_BYTES)
                }
                SummaryLineTier::AnomalyStdout
                | SummaryLineTier::ContextStdout
                | SummaryLineTier::WarningStderr => {
                    truncate_utf8_bytes(line.text, SUMMARY_CONTEXT_LINE_MAX_BYTES)
                }
            };
            let view = LogLineView {
                seq: chunk.seq,
                stream: chunk.stream,
                text,
            };
            match tier {
                SummaryLineTier::FatalStderr => tiered.fatal_stderr.push(view),
                SummaryLineTier::FatalStdoutOrChunk => tiered.fatal_stdout_or_chunk.push(view),
                SummaryLineTier::OtherStderr => tiered.other_stderr.push(view),
                SummaryLineTier::AnomalyStdout => tiered.anomaly_stdout.push(view),
                SummaryLineTier::ContextStdout => tiered.context_stdout.push(view),
                SummaryLineTier::WarningStderr => tiered.warning_stderr.push(view),
            }
        }
    }

    tiered
}

fn classify_line_tier(
    stream: LogStream,
    chunk_has_fatal_trace: bool,
    is_fatal: bool,
    is_benign_warning: bool,
    line: &str,
) -> SummaryLineTier {
    if stream == LogStream::Stderr && is_fatal {
        SummaryLineTier::FatalStderr
    } else if is_fatal {
        SummaryLineTier::FatalStdoutOrChunk
    } else if stream == LogStream::Stderr && is_benign_warning {
        SummaryLineTier::WarningStderr
    } else if chunk_has_fatal_trace {
        SummaryLineTier::FatalStdoutOrChunk
    } else if stream == LogStream::Stderr {
        SummaryLineTier::OtherStderr
    } else if is_anomaly_diagnostic_line(line) {
        SummaryLineTier::AnomalyStdout
    } else {
        SummaryLineTier::ContextStdout
    }
}

fn select_summary_log_lines(
    tiered: TieredSummaryLines,
    max_lines: usize,
    byte_budget: usize,
) -> Vec<LogLineView> {
    if max_lines == 0 || byte_budget == 0 {
        return Vec::new();
    }

    let mut selected = Vec::new();
    let mut used_bytes = 0usize;

    let buckets = [
        (tiered.fatal_stderr, true),
        (tiered.fatal_stdout_or_chunk, true),
        (tiered.other_stderr, false),
        (tiered.anomaly_stdout, false),
        (tiered.context_stdout, false),
    ];

    for (bucket, is_fatal_bucket) in buckets {
        if selected.len() >= max_lines || used_bytes >= byte_budget {
            break;
        }
        append_tier_bucket(
            &mut selected,
            &mut used_bytes,
            bucket,
            max_lines,
            byte_budget,
            is_fatal_bucket,
        );
    }

    if !tiered.warning_stderr.is_empty() && selected.len() < max_lines && used_bytes < byte_budget {
        let warning_max_lines = if selected.is_empty() {
            max_lines
        } else {
            max_lines.min(
                selected
                    .len()
                    .saturating_add(SUMMARY_MAX_BENIGN_WARNING_LINES),
            )
        };
        append_tier_bucket(
            &mut selected,
            &mut used_bytes,
            tiered.warning_stderr,
            warning_max_lines,
            byte_budget,
            false,
        );
    }

    selected
}

fn total_serialized_bucket_bytes(costs: &[usize], existing_offset: usize) -> usize {
    costs.iter().enumerate().fold(0usize, |acc, (idx, &cost)| {
        let sep = usize::from(idx > 0 || existing_offset > 0);
        acc.saturating_add(cost).saturating_add(sep)
    })
}

fn append_fallback_truncated_last(
    selected: &mut Vec<LogLineView>,
    used_bytes: &mut usize,
    last: Option<&LogLineView>,
    rem_bytes: usize,
    existing_offset: usize,
) {
    if rem_bytes < SUMMARY_MIN_FALLBACK_LINE_BYTES {
        return;
    }
    let Some(last) = last else {
        return;
    };
    let sep = existing_offset;
    let overhead = serialized_line_bytes(&LogLineView {
        seq: last.seq,
        stream: last.stream,
        text: String::new(),
    });
    let text_cap = rem_bytes.saturating_sub(overhead + sep);
    if text_cap >= 16 {
        let clipped = LogLineView {
            seq: last.seq,
            stream: last.stream,
            text: truncate_utf8_bytes(&last.text, text_cap),
        };
        let clipped_cost = serialized_line_bytes(&clipped).saturating_add(sep);
        if clipped_cost <= rem_bytes {
            selected.push(clipped);
            *used_bytes = used_bytes.saturating_add(clipped_cost);
        }
    }
}

fn append_tier_bucket(
    selected: &mut Vec<LogLineView>,
    used_bytes: &mut usize,
    bucket: Vec<LogLineView>,
    max_lines: usize,
    byte_budget: usize,
    is_fatal_bucket: bool,
) {
    if bucket.is_empty() {
        return;
    }

    let rem_lines = max_lines.saturating_sub(selected.len());
    let rem_bytes = byte_budget.saturating_sub(*used_bytes);
    if rem_lines == 0 || rem_bytes == 0 {
        return;
    }

    let costs: Vec<usize> = bucket.iter().map(serialized_line_bytes).collect();
    let existing_offset = usize::from(!selected.is_empty());
    let full_bucket_bytes = total_serialized_bucket_bytes(&costs, existing_offset);
    let has_dups = is_fatal_bucket && has_duplicate_tracebacks(&bucket);

    if bucket.len() <= rem_lines && full_bucket_bytes <= rem_bytes && !has_dups {
        selected.extend(bucket);
        *used_bytes = used_bytes.saturating_add(full_bucket_bytes);
        return;
    }

    if is_fatal_bucket && (bucket_has_python_frames(&bucket) || has_dups) {
        let distilled = distill_fatal_bucket(&bucket);
        let distilled_costs: Vec<usize> = distilled
            .iter()
            .map(|item| serialized_line_bytes(&item.view))
            .collect();
        let distilled_bytes = total_serialized_bucket_bytes(&distilled_costs, existing_offset);
        if distilled.len() <= rem_lines && distilled_bytes <= rem_bytes {
            selected.extend(distilled.into_iter().map(|item| item.view));
            *used_bytes = used_bytes.saturating_add(distilled_bytes);
            return;
        }

        let (picked_views, picked_bytes) = select_distilled_within_budget(
            distilled,
            &distilled_costs,
            rem_lines,
            rem_bytes,
            existing_offset,
        );
        if !picked_views.is_empty() {
            selected.extend(picked_views);
            *used_bytes = used_bytes.saturating_add(picked_bytes);
            return;
        }

        append_fallback_truncated_last(
            selected,
            used_bytes,
            bucket.last(),
            rem_bytes,
            existing_offset,
        );
        return;
    }

    let mut tail_indices = Vec::new();
    let mut tail_bytes = 0usize;
    for idx in (0..bucket.len()).rev() {
        if tail_indices.len() >= rem_lines {
            break;
        }
        let sep = usize::from(!tail_indices.is_empty() || existing_offset > 0);
        let needed = costs[idx].saturating_add(sep);
        if tail_bytes.saturating_add(needed) <= rem_bytes {
            tail_bytes = tail_bytes.saturating_add(needed);
            tail_indices.push(idx);
        } else {
            break;
        }
    }

    if tail_indices.is_empty() && is_fatal_bucket {
        append_fallback_truncated_last(
            selected,
            used_bytes,
            bucket.last(),
            rem_bytes,
            existing_offset,
        );
        return;
    }

    tail_indices.reverse();
    let mut bucket_slots: Vec<Option<LogLineView>> = bucket.into_iter().map(Some).collect();
    for idx in tail_indices {
        if let Some(view) = bucket_slots[idx].take() {
            selected.push(view);
        }
    }
    *used_bytes = used_bytes.saturating_add(tail_bytes);
}

fn strip_optional_single_space(s: &str) -> &str {
    s.strip_prefix(' ').unwrap_or(s)
}

fn consume_ascii_digits(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i
}

fn split_rank_prefix(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.trim_start();
    let bytes = trimmed.as_bytes();
    if bytes.is_empty() {
        return None;
    }

    if bytes[0] == b'[' {
        if bytes.len() >= 7 && bytes[1..5].eq_ignore_ascii_case(b"rank") {
            let digits_end = consume_ascii_digits(bytes, 5);
            if digits_end > 5 && bytes.get(digits_end) == Some(&b']') {
                let mut end = digits_end + 1;
                if bytes.get(end) == Some(&b':') {
                    end += 1;
                }
                let tag = &trimmed[..end];
                let rest = strip_optional_single_space(&trimmed[end..]);
                return Some((tag, rest));
            }
        }

        let first_end = consume_ascii_digits(bytes, 1);
        if first_end > 1 && bytes.get(first_end) == Some(&b',') {
            let second_end = consume_ascii_digits(bytes, first_end + 1);
            if second_end > first_end + 1 && bytes.get(second_end) == Some(&b']') {
                let stream_start = second_end + 1;
                let stream_end = stream_start + 9;
                if let Some(stream_tag) = bytes.get(stream_start..stream_end)
                    && (stream_tag.eq_ignore_ascii_case(b"<stderr>:")
                        || stream_tag.eq_ignore_ascii_case(b"<stdout>:"))
                {
                    let tag = &trimmed[..stream_end];
                    let rest = strip_optional_single_space(&trimmed[stream_end..]);
                    return Some((tag, rest));
                }
            }
        }
        return None;
    }

    if bytes.len() >= 6 && bytes[..4].eq_ignore_ascii_case(b"rank") {
        let mut idx = 4;
        if bytes.get(idx) == Some(&b' ') {
            idx += 1;
        }
        let digits_end = consume_ascii_digits(bytes, idx);
        if digits_end > idx && bytes.get(digits_end) == Some(&b':') {
            let end = digits_end + 1;
            let tag = &trimmed[..end];
            let rest = strip_optional_single_space(&trimmed[end..]);
            return Some((tag, rest));
        }
    }

    None
}

pub(crate) fn strip_rank_prefix(line: &str) -> (&str, bool) {
    match split_rank_prefix(line) {
        Some((_, body)) => (body, true),
        None => (line, false),
    }
}

pub(crate) fn normalize_volatile_fatal_signature(line: &str) -> String {
    let (body, _) = strip_rank_prefix(line);
    let trimmed = body.trim();
    let bytes = trimmed.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut copy_start = 0usize;
    let mut i = 0usize;

    while i < n {
        if bytes[i] == b'0'
            && matches!(bytes.get(i + 1), Some(b'x' | b'X'))
            && bytes.get(i + 2).is_some_and(u8::is_ascii_hexdigit)
            && (i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_'))
        {
            out.push_str(&trimmed[copy_start..i]);
            out.push_str("<H>");
            let mut j = i + 2;
            while j < n && bytes[j].is_ascii_hexdigit() {
                j += 1;
            }
            i = j;
            copy_start = j;
            continue;
        }

        let next_is_hex = bytes.get(i + 1) == Some(&b'0')
            && matches!(bytes.get(i + 2), Some(b'x' | b'X'))
            && bytes.get(i + 3).is_some_and(u8::is_ascii_hexdigit);
        let is_signed_num = matches!(bytes[i], b'+' | b'-')
            && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)
            && !next_is_hex;
        if bytes[i].is_ascii_digit() || is_signed_num {
            out.push_str(&trimmed[copy_start..i]);
            out.push_str("<N>");
            let mut j = if is_signed_num { i + 1 } else { i };
            while j < n && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if bytes.get(j) == Some(&b'.') && bytes.get(j + 1).is_some_and(u8::is_ascii_digit) {
                j += 1;
                while j < n && bytes[j].is_ascii_digit() {
                    j += 1;
                }
            }
            i = j;
            copy_start = j;
            continue;
        }

        i += 1;
    }

    out.push_str(&trimmed[copy_start..]);
    out
}

fn traceback_line_dedup_key(line: &str) -> String {
    if !is_python_frame_file_line(line)
        && !is_python_frame_continuation(line)
        && !is_traceback_start_header(line)
        && !is_repeated_marker_line(line)
    {
        normalize_volatile_fatal_signature(line)
    } else {
        strip_rank_prefix(line).0.trim().to_owned()
    }
}

fn traceback_dedup_signature(lines: &[LogLineView]) -> Vec<String> {
    lines
        .iter()
        .map(|l| traceback_line_dedup_key(&l.text))
        .collect()
}

fn same_rank_context(a: Option<&str>, b: Option<&str>) -> bool {
    match (a, b) {
        (Some(ta), Some(tb)) => ta.eq_ignore_ascii_case(tb),
        (None, None) => true,
        _ => false,
    }
}

fn is_traceback_start_header(line: &str) -> bool {
    let (body, _) = strip_rank_prefix(line);
    body.trim().starts_with("Traceback (")
}

fn has_duplicate_tracebacks(bucket: &[LogLineView]) -> bool {
    let mut tb_headers = 0usize;
    let mut has_rank_fatal_collision = false;
    let mut seen_rank_fatals: HashSet<String> = HashSet::new();
    for line in bucket {
        let (body, had_rank) = strip_rank_prefix(&line.text);
        let trimmed = body.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("Traceback (") {
            tb_headers = tb_headers.saturating_add(1);
        } else if had_rank
            && is_fatal_diagnostic_line(&line.text)
            && !seen_rank_fatals.insert(normalize_volatile_fatal_signature(&line.text))
        {
            has_rank_fatal_collision = true;
        }
    }
    if tb_headers < 2 && !has_rank_fatal_collision {
        return false;
    }
    let segments = segment_fatal_bucket(bucket);
    let mut exact_sigs: HashSet<Vec<String>> = HashSet::new();
    let mut seen_fps: Vec<CompactBlockFingerprint> = Vec::new();
    let mut standalone_fatals: HashSet<String> = HashSet::new();
    for segment in segments {
        match segment {
            BucketSegment::Traceback { lines, .. } => {
                let sig = traceback_dedup_signature(&lines);
                if !exact_sigs.insert(sig) {
                    return true;
                }
                let cand_fp = build_compact_fingerprint(&lines);
                if seen_fps
                    .iter()
                    .any(|rep| compact_fingerprints_compatible(rep, &cand_fp).is_some())
                {
                    return true;
                }
                seen_fps.push(cand_fp);
            }
            BucketSegment::Standalone(view) => {
                let (_, had_rank) = strip_rank_prefix(&view.text);
                if had_rank
                    && is_fatal_diagnostic_line(&view.text)
                    && !standalone_fatals.insert(normalize_volatile_fatal_signature(&view.text))
                {
                    return true;
                }
            }
        }
    }
    false
}

fn bucket_has_python_frames(bucket: &[LogLineView]) -> bool {
    bucket
        .iter()
        .any(|line| is_python_frame_file_line(&line.text))
}

fn is_python_frame_file_line(line: &str) -> bool {
    let (body, _) = strip_rank_prefix(line);
    let trimmed = body.trim_start();
    if let Some(rest) = trimmed.strip_prefix("File \"")
        && let Some(end_quote) = rest.find('"')
    {
        return rest[end_quote + 1..].starts_with(", line ");
    }
    false
}

fn extract_python_frame_path(line: &str) -> Option<&str> {
    let (body, _) = strip_rank_prefix(line);
    let trimmed = body.trim_start();
    let rest = trimmed.strip_prefix("File \"")?;
    let end_quote = rest.find('"')?;
    Some(&rest[..end_quote])
}

fn is_library_frame_line(line: &str) -> bool {
    let Some(path) = extract_python_frame_path(line) else {
        return false;
    };
    let lower = path.to_ascii_lowercase();
    const LIBRARY_PATH_MARKERS: [&str; 9] = [
        "site-packages/",
        "site-packages\\",
        "dist-packages/",
        "dist-packages\\",
        "/lib/python",
        "\\lib\\python",
        "<frozen ",
        "importlib._bootstrap",
        "runpy.py",
    ];
    LIBRARY_PATH_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

fn is_caret_line(line: &str) -> bool {
    let (body, _) = strip_rank_prefix(line);
    let trimmed = body.trim();
    !trimmed.is_empty() && trimmed.chars().all(|c| c == '~' || c == '^' || c == ' ')
}

fn is_python_frame_continuation(line: &str) -> bool {
    if is_python_frame_file_line(line) || is_traceback_header(line) {
        return false;
    }
    let (body, had_rank) = strip_rank_prefix(line);
    if body.trim().is_empty() {
        return false;
    }
    is_caret_line(line)
        || body.starts_with("    ")
        || body.starts_with('\t')
        || (had_rank && body.starts_with("   "))
}

fn is_chained_exception_connector(line: &str) -> bool {
    let (body, _) = strip_rank_prefix(line);
    let trimmed = body.trim();
    trimmed.starts_with("During handling of the above exception")
        || trimmed.starts_with("The above exception was the direct cause")
        || trimmed.starts_with("Caused by:")
}

fn classify_non_frame_priority(line: &str) -> u8 {
    if is_chained_exception_connector(line) {
        DistilledPriority::ExceptionOrConnector as u8
    } else if is_traceback_header(line) {
        DistilledPriority::HeaderOrOmission as u8
    } else if is_fatal_diagnostic_line(line) {
        DistilledPriority::ExceptionOrConnector as u8
    } else {
        DistilledPriority::Other as u8
    }
}

fn flush_pending_frames(pending: &mut Vec<FrameGroup>, out: &mut Vec<DistilledLine>) {
    if pending.is_empty() {
        return;
    }
    let last_idx = pending.len() - 1;
    let mut omitted_count = 0usize;
    let mut first_omitted_meta: Option<(u64, LogStream)> = None;

    for (idx, group) in pending.drain(..).enumerate() {
        let is_innermost = idx == last_idx;
        let keep = !group.is_library || is_innermost;
        if keep {
            if omitted_count > 0
                && let Some((seq, stream)) = first_omitted_meta.take()
            {
                let plural = if omitted_count == 1 { "" } else { "s" };
                out.push(DistilledLine {
                    view: LogLineView {
                        seq,
                        stream,
                        text: format!("[... {omitted_count} library frame{plural} omitted ...]"),
                    },
                    priority: DistilledPriority::HeaderOrOmission as u8,
                });
                omitted_count = 0;
            }
            let (file_prio, source_prio) = if !group.is_library {
                (
                    DistilledPriority::UserFrameFile as u8,
                    DistilledPriority::UserFrameSource as u8,
                )
            } else {
                (
                    DistilledPriority::InnermostFrameFile as u8,
                    DistilledPriority::InnermostFrameSource as u8,
                )
            };
            for (line_idx, view) in group.lines.into_iter().enumerate() {
                let priority = if line_idx == 0 {
                    file_prio
                } else if is_caret_line(&view.text) {
                    DistilledPriority::Other as u8
                } else {
                    source_prio
                };
                out.push(DistilledLine { view, priority });
            }
        } else {
            if omitted_count == 0
                && let Some(first) = group.lines.first()
            {
                first_omitted_meta = Some((first.seq, first.stream));
            }
            omitted_count = omitted_count.saturating_add(group.omitted_weight);
        }
    }
}

fn segment_fatal_bucket(bucket: &[LogLineView]) -> Vec<BucketSegment> {
    let mut segments = Vec::new();
    let mut i = 0usize;

    while i < bucket.len() {
        if is_traceback_start_header(&bucket[i].text) {
            let start_tag = split_rank_prefix(&bucket[i].text).map(|(tag, _)| tag);
            let had_rank = start_tag.is_some();
            let mut block_lines = Vec::new();

            loop {
                block_lines.push(bucket[i].clone());
                i += 1;

                while i < bucket.len() {
                    let line_text = &bucket[i].text;
                    if is_traceback_start_header(line_text) {
                        break;
                    }
                    let line_tag = split_rank_prefix(line_text).map(|(tag, _)| tag);
                    if is_repeated_marker_line(line_text) {
                        let bridges = bucket.get(i + 1).is_some_and(|next| {
                            let next_tag = split_rank_prefix(&next.text).map(|(tag, _)| tag);
                            same_rank_context(start_tag, next_tag)
                                && !is_traceback_start_header(&next.text)
                                && (is_stack_frame_or_continuation(&next.text)
                                    || is_fatal_diagnostic_line(&next.text))
                        });
                        if bridges {
                            block_lines.push(bucket[i].clone());
                            i += 1;
                            continue;
                        }
                        break;
                    }
                    if !same_rank_context(start_tag, line_tag) {
                        break;
                    }
                    if is_stack_frame_or_continuation(line_text) {
                        block_lines.push(bucket[i].clone());
                        i += 1;
                    } else {
                        break;
                    }
                }

                if i < bucket.len() {
                    let line_text = &bucket[i].text;
                    let line_tag = split_rank_prefix(line_text).map(|(tag, _)| tag);
                    if same_rank_context(start_tag, line_tag)
                        && !is_traceback_start_header(line_text)
                        && !is_chained_exception_connector(line_text)
                        && is_fatal_diagnostic_line(line_text)
                    {
                        block_lines.push(bucket[i].clone());
                        i += 1;
                    }
                }

                if i < bucket.len() {
                    let line_text = &bucket[i].text;
                    let line_tag = split_rank_prefix(line_text).map(|(tag, _)| tag);
                    if same_rank_context(start_tag, line_tag)
                        && is_chained_exception_connector(line_text)
                    {
                        block_lines.push(bucket[i].clone());
                        i += 1;
                        if i < bucket.len() {
                            let next_text = &bucket[i].text;
                            let next_tag = split_rank_prefix(next_text).map(|(tag, _)| tag);
                            if same_rank_context(start_tag, next_tag)
                                && is_traceback_start_header(next_text)
                            {
                                continue;
                            }
                        }
                    }
                }

                break;
            }

            segments.push(BucketSegment::Traceback {
                lines: block_lines,
                had_rank,
            });
        } else {
            segments.push(BucketSegment::Standalone(bucket[i].clone()));
            i += 1;
        }
    }

    segments
}

fn build_compact_fingerprint(lines: &[LogLineView]) -> CompactBlockFingerprint {
    let mut has_repeated_marker = false;
    let mut outermost_frame: Option<String> = None;
    let mut innermost_frame: Option<String> = None;
    let mut user_frame_files: Vec<String> = Vec::new();
    let mut fatal_lines: Vec<String> = Vec::new();

    for line in lines {
        if is_repeated_marker_line(&line.text) {
            has_repeated_marker = true;
            continue;
        }
        let (body, _) = strip_rank_prefix(&line.text);
        let trimmed = body.trim();
        if is_python_frame_file_line(&line.text) {
            if outermost_frame.is_none() {
                outermost_frame = Some(trimmed.to_owned());
            }
            innermost_frame = Some(trimmed.to_owned());
            if !is_library_frame_line(&line.text) {
                user_frame_files.push(trimmed.to_owned());
            }
        } else if !is_traceback_start_header(&line.text)
            && !is_python_frame_continuation(&line.text)
            && (is_chained_exception_connector(&line.text) || is_fatal_diagnostic_line(&line.text))
        {
            fatal_lines.push(normalize_volatile_fatal_signature(&line.text));
        }
    }

    CompactBlockFingerprint {
        has_repeated_marker,
        outermost_frame,
        innermost_frame,
        user_frame_files,
        fatal_lines,
    }
}

fn is_ordered_subsequence(needle: &[String], haystack: &[String]) -> bool {
    let mut n_idx = 0usize;
    for item in haystack {
        if n_idx < needle.len() && needle[n_idx] == *item {
            n_idx += 1;
        }
    }
    n_idx == needle.len()
}

fn compact_fingerprints_compatible(
    rep: &CompactBlockFingerprint,
    cand: &CompactBlockFingerprint,
) -> Option<bool> {
    if !rep.has_repeated_marker && !cand.has_repeated_marker {
        return None;
    }
    if rep.fatal_lines.is_empty() || rep.fatal_lines != cand.fatal_lines {
        return None;
    }
    if rep.outermost_frame != cand.outermost_frame || rep.innermost_frame != cand.innermost_frame {
        return None;
    }
    if rep.user_frame_files == cand.user_frame_files {
        return Some(false);
    }
    if cand.has_repeated_marker
        && is_ordered_subsequence(&cand.user_frame_files, &rep.user_frame_files)
    {
        return Some(false);
    }
    if rep.has_repeated_marker
        && is_ordered_subsequence(&rep.user_frame_files, &cand.user_frame_files)
    {
        return Some(true);
    }
    None
}

fn find_compatible_traceback_record(
    records: &[DedupRecord],
    cand_fp: &CompactBlockFingerprint,
) -> Option<(usize, bool)> {
    let mut fallback: Option<(usize, bool)> = None;
    for (idx, rec) in records.iter().enumerate().rev() {
        if rec.kind != DedupRecordKind::Traceback {
            continue;
        }
        let Some(rep_fp) = rec.fingerprint.as_ref() else {
            continue;
        };
        if let Some(upgrade) = compact_fingerprints_compatible(rep_fp, cand_fp) {
            if rep_fp.user_frame_files == cand_fp.user_frame_files {
                return Some((idx, upgrade));
            }
            if fallback.is_none() {
                fallback = Some((idx, upgrade));
            }
        }
    }
    fallback
}

fn deduplicate_traceback_segments(segments: Vec<BucketSegment>) -> Vec<DedupStreamItem> {
    let mut records: Vec<DedupRecord> = Vec::with_capacity(segments.len());
    let mut exact_tb_map: HashMap<Vec<String>, usize> = HashMap::new();
    let mut standalone_fatal_map: HashMap<String, usize> = HashMap::new();

    for segment in segments {
        match segment {
            BucketSegment::Traceback { lines, had_rank } => {
                let sig = traceback_dedup_signature(&lines);
                if let Some(&idx) = exact_tb_map.get(&sig) {
                    records[idx].dup_count = records[idx].dup_count.saturating_add(1);
                    records[idx].any_rank |= had_rank;
                    continue;
                }
                let cand_fp = build_compact_fingerprint(&lines);
                if let Some((idx, upgrade)) = find_compatible_traceback_record(&records, &cand_fp) {
                    records[idx].dup_count = records[idx].dup_count.saturating_add(1);
                    records[idx].any_rank |= had_rank;
                    exact_tb_map.entry(sig).or_insert(idx);
                    if upgrade {
                        records[idx].lines = lines;
                        records[idx].fingerprint = Some(cand_fp);
                    }
                    continue;
                }
                let new_idx = records.len();
                exact_tb_map.insert(sig, new_idx);
                records.push(DedupRecord {
                    kind: DedupRecordKind::Traceback,
                    lines,
                    dup_count: 0,
                    any_rank: had_rank,
                    fingerprint: Some(cand_fp),
                });
            }
            BucketSegment::Standalone(view) => {
                let (_, had_rank) = strip_rank_prefix(&view.text);
                if had_rank && is_fatal_diagnostic_line(&view.text) {
                    let key = normalize_volatile_fatal_signature(&view.text);
                    if let Some(&idx) = standalone_fatal_map.get(&key) {
                        records[idx].dup_count = records[idx].dup_count.saturating_add(1);
                    } else {
                        let new_idx = records.len();
                        standalone_fatal_map.insert(key, new_idx);
                        records.push(DedupRecord {
                            kind: DedupRecordKind::StandaloneFatal,
                            lines: vec![view],
                            dup_count: 0,
                            any_rank: true,
                            fingerprint: None,
                        });
                    }
                } else {
                    records.push(DedupRecord {
                        kind: DedupRecordKind::PassThrough,
                        lines: vec![view],
                        dup_count: 0,
                        any_rank: false,
                        fingerprint: None,
                    });
                }
            }
        }
    }

    let mut items = Vec::new();
    for rec in records {
        let marker_meta = rec.lines.last().map(|l| (l.seq, l.stream));
        for view in rec.lines {
            items.push(DedupStreamItem::Line(view));
        }
        if rec.dup_count > 0
            && let Some((seq, stream)) = marker_meta
        {
            let plural = if rec.dup_count == 1 { "" } else { "s" };
            let text = match rec.kind {
                DedupRecordKind::Traceback => {
                    if rec.any_rank {
                        format!(
                            "[... {} duplicate rank traceback{plural} collapsed ...]",
                            rec.dup_count
                        )
                    } else {
                        format!(
                            "[... {} duplicate traceback{plural} collapsed ...]",
                            rec.dup_count
                        )
                    }
                }
                DedupRecordKind::StandaloneFatal => {
                    format!(
                        "[... {} duplicate rank fatal line{plural} collapsed ...]",
                        rec.dup_count
                    )
                }
                DedupRecordKind::PassThrough => continue,
            };
            items.push(DedupStreamItem::CollapseMarker(LogLineView {
                seq,
                stream,
                text,
            }));
        }
    }
    items
}

fn distill_fatal_bucket(bucket: &[LogLineView]) -> Vec<DistilledLine> {
    let segments = segment_fatal_bucket(bucket);
    let deduped = deduplicate_traceback_segments(segments);

    let mut i = 0usize;
    let mut pending_frames: Vec<FrameGroup> = Vec::new();
    let mut out: Vec<DistilledLine> = Vec::new();
    let mut fatal_cont = FatalContinuationMode::None;

    while i < deduped.len() {
        match &deduped[i] {
            DedupStreamItem::CollapseMarker(view) => {
                flush_pending_frames(&mut pending_frames, &mut out);
                fatal_cont = FatalContinuationMode::None;
                out.push(DistilledLine {
                    view: view.clone(),
                    priority: DistilledPriority::CollapseMarker as u8,
                });
                i += 1;
            }
            DedupStreamItem::Line(view) => {
                if is_python_frame_file_line(&view.text) {
                    fatal_cont = FatalContinuationMode::None;
                    let is_library = is_library_frame_line(&view.text);
                    let mut group_lines = vec![view.clone()];
                    i += 1;
                    while let Some(DedupStreamItem::Line(cont)) = deduped.get(i)
                        && is_python_frame_continuation(&cont.text)
                    {
                        group_lines.push(cont.clone());
                        i += 1;
                    }
                    pending_frames.push(FrameGroup {
                        lines: group_lines,
                        is_library,
                        omitted_weight: 1,
                    });
                } else if !pending_frames.is_empty()
                    && let Some(repeat_count) = parse_repeated_marker_count(&view.text)
                    && matches!(
                        deduped.get(i + 1),
                        Some(DedupStreamItem::Line(next)) if is_python_frame_file_line(&next.text)
                    )
                {
                    pending_frames.push(FrameGroup {
                        lines: vec![view.clone()],
                        is_library: true,
                        omitted_weight: (repeat_count / 2).max(1),
                    });
                    i += 1;
                } else {
                    flush_pending_frames(&mut pending_frames, &mut out);
                    let (body, _) = strip_rank_prefix(&view.text);
                    let trimmed = body.trim();
                    let direct_fatal = is_fatal_diagnostic_line(&view.text);
                    let next_line = match deduped.get(i + 1) {
                        Some(DedupStreamItem::Line(next)) => Some(next.text.as_str()),
                        _ => None,
                    };
                    let is_cont = advance_fatal_continuation(
                        &mut fatal_cont,
                        body,
                        trimmed,
                        direct_fatal,
                        next_line,
                    );
                    let priority = if is_cont {
                        DistilledPriority::UserFrameSource as u8
                    } else {
                        classify_non_frame_priority(&view.text)
                    };
                    out.push(DistilledLine {
                        view: view.clone(),
                        priority,
                    });
                    i += 1;
                }
            }
        }
    }
    flush_pending_frames(&mut pending_frames, &mut out);
    out
}

fn select_distilled_within_budget(
    distilled: Vec<DistilledLine>,
    costs: &[usize],
    rem_lines: usize,
    rem_bytes: usize,
    existing_offset: usize,
) -> (Vec<LogLineView>, usize) {
    let mut chosen = vec![false; distilled.len()];
    let mut chosen_count = 0usize;
    let mut chosen_bytes = 0usize;

    for target_prio in 0..=DistilledPriority::Other as u8 {
        if chosen_count >= rem_lines {
            break;
        }
        for idx in (0..distilled.len()).rev() {
            if chosen_count >= rem_lines {
                break;
            }
            if chosen[idx] || distilled[idx].priority != target_prio {
                continue;
            }
            let sep = usize::from(chosen_count > 0 || existing_offset > 0);
            let needed = costs[idx].saturating_add(sep);
            if chosen_bytes.saturating_add(needed) <= rem_bytes {
                chosen[idx] = true;
                chosen_count = chosen_count.saturating_add(1);
                chosen_bytes = chosen_bytes.saturating_add(needed);
            }
        }
    }

    let mut picked = Vec::with_capacity(chosen_count);
    for (idx, item) in distilled.into_iter().enumerate() {
        if chosen[idx] {
            picked.push(item.view);
        }
    }
    (picked, chosen_bytes)
}

fn is_tqdm_bar_char(c: char) -> bool {
    matches!(
        c,
        ' ' | '#' | '=' | '-' | '>' | '.' | '_' | '0'..='9' | '\u{2500}'..='\u{259F}'
    )
}

fn is_tqdm_progress_bar_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = trimmed[search_from..].find("%|") {
        let pos = search_from + rel;
        if pos > 0 && bytes[pos - 1].is_ascii_digit() {
            let mut d_start = pos;
            while d_start > 0 && bytes[d_start - 1].is_ascii_digit() {
                d_start -= 1;
            }
            let digit_len = pos - d_start;
            let left_ok = d_start == 0
                || bytes[d_start - 1].is_ascii_whitespace()
                || matches!(bytes[d_start - 1], b':' | b'(' | b'[');
            if (1..=3).contains(&digit_len) && left_ok {
                let after_open = &trimmed[pos + 2..];
                if let Some(close_bar) = after_open.find('|') {
                    let bar = &after_open[..close_bar];
                    if !bar.is_empty() && bar.chars().all(is_tqdm_bar_char) {
                        return true;
                    }
                }
            }
        }
        search_from = pos + 2;
    }
    false
}

fn is_benign_stderr_info_or_progress_line(line: &str) -> bool {
    let (body, _) = strip_rank_prefix(line);
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return false;
    }
    if is_tqdm_progress_bar_line(trimmed) || is_benign_torch_cpp_info_line(trimmed) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    const INFO_DEBUG_PREFIXES: [&str; 6] =
        ["info:", "debug:", "[info]", "[debug]", "info ", "debug "];
    if INFO_DEBUG_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
    {
        return true;
    }
    const INFO_DEBUG_MARKERS: [&str; 6] = [
        " - info - ",
        " - debug - ",
        " | info | ",
        " | debug | ",
        " [info] ",
        " [debug] ",
    ];
    INFO_DEBUG_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

fn is_benign_stderr_warning_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.starts_with("warnings.warn(") || trimmed.contains("warnings.warn(") {
        return true;
    }
    const WARNING_MARKERS: [&str; 5] = [
        "UserWarning",
        "FutureWarning",
        "DeprecationWarning",
        "PendingDeprecationWarning",
        "RuntimeWarning",
    ];
    for marker in WARNING_MARKERS {
        if let Some(pos) = trimmed.find(marker) {
            let left_ok = pos == 0 || !is_word_byte(trimmed.as_bytes()[pos - 1]);
            let after = &trimmed[pos + marker.len()..];
            let right_ok = after.is_empty() || after.starts_with(':') || after.starts_with('(');
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
}

fn parse_repeated_marker_count(line: &str) -> Option<usize> {
    let trimmed = line.trim();
    let inner = trimmed
        .strip_prefix("[repeated ")
        .and_then(|s| s.strip_suffix("x]"))?;
    if inner.is_empty() || !inner.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    inner.parse::<usize>().ok()
}

fn is_repeated_marker_line(line: &str) -> bool {
    parse_repeated_marker_count(line).is_some()
}

fn serialized_line_bytes(view: &LogLineView) -> usize {
    serde_json::to_string(view).map_or_else(|_| view.text.len().saturating_add(64), |s| s.len())
}

fn is_traceback_header(line: &str) -> bool {
    let (body, _) = strip_rank_prefix(line);
    let trimmed = body.trim();
    trimmed.starts_with("Traceback (most recent call last):")
        || trimmed.starts_with("Traceback (")
        || trimmed.starts_with("stack backtrace:")
        || trimmed.starts_with("During handling of the above exception")
        || trimmed.starts_with("The above exception was the direct cause")
}

fn is_stack_frame_or_continuation(line: &str) -> bool {
    let (body, had_rank) = strip_rank_prefix(line);
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return false;
    }
    if body.starts_with("  File \"")
        || body.starts_with("\tFile \"")
        || trimmed.starts_with("File \"")
        || trimmed.starts_with("at ")
        || trimmed.starts_with("Caused by:")
    {
        return true;
    }
    if (body.starts_with("    ") || body.starts_with('\t') || (had_rank && body.starts_with("   ")))
        && !trimmed.is_empty()
    {
        return true;
    }
    if trimmed.chars().all(|c| c == '~' || c == '^' || c == ' ') {
        return true;
    }
    let bytes = trimmed.as_bytes();
    let mut digits = 0;
    while digits < bytes.len() && bytes[digits].is_ascii_digit() {
        digits += 1;
    }
    digits > 0 && digits < bytes.len() && bytes[digits] == b':'
}

fn is_pytest_assertion_diff_line(body: &str) -> bool {
    body.strip_prefix("E   ")
        .or_else(|| body.strip_prefix("E\t"))
        .is_some_and(|rest| !rest.trim().is_empty())
}

fn has_hydra_not_in_struct(lower: &str) -> bool {
    let needle = "is not in struct";
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(needle) {
        let pos = search_from + rel;
        let before = &lower[..pos];
        if has_standalone_word(before, "key") || before.contains('\'') || before.contains('"') {
            return true;
        }
        search_from = pos + needle.len();
    }
    false
}

fn has_hydra_config_load_error(lower: &str) -> bool {
    (lower.starts_with("in '") || lower.starts_with("in \""))
        && (lower.contains("could not find ") || lower.contains("could not load "))
}

fn is_gnu_make_fatal_line(lower: &str) -> bool {
    if lower.starts_with("make: *** ") {
        return true;
    }
    if let Some(rest) = lower.strip_prefix("make[") {
        let digits_end = consume_ascii_digits(rest.as_bytes(), 0);
        if digits_end > 0 && rest[digits_end..].starts_with("]: *** ") {
            return true;
        }
    }
    false
}

fn is_cmake_error_line(lower: &str) -> bool {
    lower.starts_with("cmake error")
        || lower.contains("cmake error:")
        || lower.contains("cmake error at ")
        || lower.contains("cmake error in ")
}

fn starts_with_ascii_ci(s: &str, prefix: &[u8]) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn is_rustc_fatal_header(trimmed: &str) -> bool {
    if starts_with_ascii_ci(trimmed, b"error:") {
        return true;
    }
    if starts_with_ascii_ci(trimmed, b"error[") {
        let rest = &trimmed[6..];
        if let Some(close) = rest.find(']') {
            return close > 0 && rest[close + 1..].starts_with(':');
        }
    }
    false
}

fn is_rustc_span_continuation_line(trimmed: &str) -> bool {
    if trimmed.starts_with("--> ")
        || trimmed == "|"
        || trimmed.starts_with("| ")
        || trimmed.starts_with("= note:")
        || trimmed.starts_with("= help:")
    {
        return true;
    }
    let bytes = trimmed.as_bytes();
    let digits_end = consume_ascii_digits(bytes, 0);
    if digits_end > 0 {
        let mut idx = digits_end;
        while idx < bytes.len() && bytes[idx] == b' ' {
            idx += 1;
        }
        if bytes.get(idx) == Some(&b'|')
            && bytes.get(idx + 1).is_none_or(|&b| b == b' ' || b == b'\t')
        {
            return true;
        }
    }
    false
}

fn is_validation_error_header(trimmed: &str) -> bool {
    trimmed.contains("ValidationError:") || trimmed.ends_with("ValidationError")
}

fn is_validation_error_field_path_line(body: &str) -> bool {
    if body.starts_with(' ') || body.starts_with('\t') {
        return false;
    }
    let trimmed = body.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return false;
    }
    trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'[' | b']'))
        && trimmed
            .bytes()
            .any(|b| b.is_ascii_alphabetic() || b == b'_')
}

fn is_validation_error_detail_line(line: &str) -> bool {
    let (body, _) = strip_rank_prefix(line);
    (body.starts_with(' ') || body.starts_with('\t'))
        && (body.contains("[type=") || body.contains("For further information visit"))
}

pub(crate) fn has_assertion_failed(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find("assertion ") {
        let pos = search_from + rel;
        let left_ok = pos == 0 || !is_word_byte(bytes[pos - 1]);
        if left_ok {
            let tail = &lower[pos + "assertion".len()..];
            let tail_bytes = tail.as_bytes();
            let mut f_pos = 0usize;
            while let Some(f_rel) = tail[f_pos..].find(" failed") {
                let idx = f_pos + f_rel;
                let end_idx = idx + " failed".len();
                let right_ok = match tail_bytes.get(end_idx) {
                    None => true,
                    Some(&b) => matches!(b, b'.' | b':' | b',') || b.is_ascii_whitespace(),
                };
                if right_ok {
                    return true;
                }
                f_pos = end_idx;
            }
            return false;
        }
        search_from = pos + "assertion ".len();
    }
    false
}

fn is_cpp_terminate_line(lower: &str) -> bool {
    lower.contains("terminate called after throwing")
        || lower.contains("terminate called without an active exception")
}

fn has_backend_compiler_failed(lower: &str) -> bool {
    let needle = "backendcompilerfailed";
    let bytes = lower.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(needle) {
        let pos = search_from + rel;
        let left_ok = pos == 0
            || matches!(bytes[pos - 1], b'.' | b'[')
            || bytes[pos - 1].is_ascii_whitespace();
        let end = pos + needle.len();
        let right_ok = match bytes.get(end) {
            None => true,
            Some(&b) => b == b':' || b.is_ascii_whitespace(),
        };
        if left_ok && right_ok {
            return true;
        }
        search_from = end;
    }
    false
}

fn is_sanitizer_fatal_line(lower: &str) -> bool {
    const SANITIZERS: [&str; 5] = [
        "addresssanitizer:",
        "undefinedbehaviorsanitizer:",
        "threadsanitizer:",
        "memorysanitizer:",
        "leaksanitizer:",
    ];
    SANITIZERS.iter().any(|needle| lower.contains(needle))
}

fn is_curl_error_line(trimmed: &str) -> bool {
    if !starts_with_ascii_ci(trimmed, b"curl: (") {
        return false;
    }
    let rest = &trimmed.as_bytes()[7..];
    let digits_end = consume_ascii_digits(rest, 0);
    (1..=3).contains(&digits_end) && rest.get(digits_end) == Some(&b')')
}

fn is_apt_error_line(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("E: ") else {
        return false;
    };
    if rest.len() < 8 || !rest.as_bytes().first().is_some_and(u8::is_ascii_uppercase) {
        return false;
    }
    let first_word = rest.split_ascii_whitespace().next().unwrap_or("");
    first_word.len() >= 2
        && first_word
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || b == b'-')
}

fn has_conda_resolve_package_not_found(trimmed: &str) -> bool {
    let needle = "ResolvePackageNotFound:";
    let bytes = trimmed.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = trimmed[search_from..].find(needle) {
        let pos = search_from + rel;
        let left_ok = pos == 0 || !is_word_byte(bytes[pos - 1]);
        if left_ok {
            return true;
        }
        search_from = pos + needle.len();
    }
    false
}

pub(crate) fn has_fatal_colon_header(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let needle = "fatal";
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(needle) {
        let pos = search_from + rel;
        let after = pos + needle.len();
        let left_ok = pos == 0
            || bytes[pos - 1].is_ascii_whitespace()
            || matches!(bytes[pos - 1], b'[' | b':');
        if left_ok {
            let mut idx = after;
            let max_idx = after.saturating_add(8).min(bytes.len());
            while idx < max_idx && matches!(bytes[idx], b' ' | b'\t') {
                idx += 1;
            }
            if bytes.get(idx) == Some(&b':') {
                return true;
            }
        }
        search_from = after;
    }
    false
}

fn is_preceded_by_zero_count(bytes: &[u8], pos: usize) -> bool {
    let mut token_end = pos;
    while token_end > 0 && bytes[token_end - 1].is_ascii_whitespace() {
        token_end -= 1;
    }
    let mut token_start = token_end;
    while token_start > 0
        && !bytes[token_start - 1].is_ascii_whitespace()
        && !matches!(bytes[token_start - 1], b'(' | b'[' | b',' | b';' | b'=')
    {
        token_start -= 1;
    }
    token_start < token_end && bytes[token_start..token_end].iter().all(|&b| b == b'0')
}

pub(crate) fn has_killed_process_diagnostic(lower: &str) -> bool {
    let needle = "killed process";
    let bytes = lower.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(needle) {
        let pos = search_from + rel;
        let end_idx = pos + needle.len();
        let left_ok =
            (pos == 0 || !is_word_byte(bytes[pos - 1])) && !is_preceded_by_zero_count(bytes, pos);
        let right_ok = match bytes.get(end_idx) {
            None => true,
            Some(&b) => b.is_ascii_whitespace() || matches!(b, b':' | b'.' | b',' | b'('),
        };
        if left_ok && right_ok {
            return true;
        }
        search_from = end_idx;
    }
    false
}

fn is_latex_fatal_header(trimmed_lower: &str) -> bool {
    if !trimmed_lower.starts_with("! ") {
        return false;
    }
    const LATEX_FATAL_PREFIXES: [&str; 9] = [
        "! undefined control sequence",
        "! emergency stop",
        "! missing $ inserted",
        "! extra }, or forgotten $",
        "! misplaced alignment tab",
        "! runaway argument",
        "! file ended while scanning",
        "! too many }'s",
        "! latex error:",
    ];
    if LATEX_FATAL_PREFIXES
        .iter()
        .any(|prefix| trimmed_lower.starts_with(prefix))
    {
        return true;
    }
    trimmed_lower.starts_with("! package ") && trimmed_lower.contains(" error:")
}

fn is_tex_line_pointer(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("l.") else {
        return false;
    };
    let bytes = rest.as_bytes();
    let digits_end = consume_ascii_digits(bytes, 0);
    digits_end > 0 && (digits_end == bytes.len() || bytes[digits_end] == b' ')
}

fn is_tex_error_continuation_line(body: &str, trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return false;
    }
    if is_tex_line_pointer(trimmed) {
        return true;
    }
    if trimmed.starts_with("<*> ")
        || trimmed.starts_with("<argument> ")
        || trimmed.starts_with("<recently read> ")
    {
        return true;
    }
    body.starts_with("  ") || body.starts_with('\t')
}

fn fatal_continuation_mode_for_header(trimmed: &str) -> FatalContinuationMode {
    if trimmed.starts_with("! ") && is_latex_fatal_header(&trimmed.to_ascii_lowercase()) {
        FatalContinuationMode::TexError {
            remaining: MAX_TEX_ERROR_CONTINUATION_LINES,
        }
    } else if is_rustc_fatal_header(trimmed) {
        FatalContinuationMode::RustcSpan {
            remaining: MAX_FATAL_CONTINUATION_LINES,
        }
    } else if has_error_or_exception_class(trimmed) {
        FatalContinuationMode::ExceptionDetail {
            remaining: MAX_FATAL_CONTINUATION_LINES,
            is_validation_error: is_validation_error_header(trimmed),
        }
    } else if has_conda_resolve_package_not_found(trimmed) {
        FatalContinuationMode::ExceptionDetail {
            remaining: MAX_FATAL_CONTINUATION_LINES,
            is_validation_error: false,
        }
    } else {
        let lower = trimmed.to_ascii_lowercase();
        if is_cpp_terminate_line(&lower)
            || has_backend_compiler_failed(&lower)
            || is_sanitizer_fatal_line(&lower)
        {
            FatalContinuationMode::ExceptionDetail {
                remaining: MAX_FATAL_CONTINUATION_LINES,
                is_validation_error: false,
            }
        } else {
            FatalContinuationMode::None
        }
    }
}

fn advance_fatal_continuation(
    mode: &mut FatalContinuationMode,
    body: &str,
    trimmed: &str,
    direct_fatal: bool,
    next_line: Option<&str>,
) -> bool {
    let matched_continuation = match *mode {
        FatalContinuationMode::None => false,
        FatalContinuationMode::RustcSpan { remaining } => {
            if remaining > 0 && is_rustc_span_continuation_line(trimmed) {
                *mode = if remaining > 1 {
                    FatalContinuationMode::RustcSpan {
                        remaining: remaining - 1,
                    }
                } else {
                    FatalContinuationMode::None
                };
                true
            } else {
                false
            }
        }
        FatalContinuationMode::TexError { remaining } => {
            if remaining > 0 && is_tex_error_continuation_line(body, trimmed) {
                *mode = if remaining > 1 {
                    FatalContinuationMode::TexError {
                        remaining: remaining - 1,
                    }
                } else {
                    FatalContinuationMode::None
                };
                true
            } else {
                false
            }
        }
        FatalContinuationMode::ExceptionDetail {
            remaining,
            is_validation_error,
        } => {
            let is_indented = body.starts_with(' ') || body.starts_with('\t');
            let is_field_path = is_validation_error
                && is_validation_error_field_path_line(body)
                && next_line.is_some_and(is_validation_error_detail_line);
            if remaining > 0 && (is_indented || is_field_path) {
                *mode = if remaining > 1 {
                    FatalContinuationMode::ExceptionDetail {
                        remaining: remaining - 1,
                        is_validation_error,
                    }
                } else {
                    FatalContinuationMode::None
                };
                true
            } else {
                false
            }
        }
    };

    if matched_continuation {
        return true;
    }

    if direct_fatal {
        *mode = fatal_continuation_mode_for_header(trimmed);
        return false;
    }

    *mode = FatalContinuationMode::None;
    false
}

fn is_cargo_test_fatal_line(trimmed: &str) -> bool {
    (trimmed.starts_with("test ") && trimmed.ends_with(" ... FAILED"))
        || trimmed.starts_with("test result: FAILED.")
}

fn is_go_test_fatal_line(trimmed: &str) -> bool {
    trimmed.starts_with("--- FAIL: ")
}

fn is_r_bioconductor_fatal_line(trimmed: &str) -> bool {
    (trimmed.starts_with("Error in ") && trimmed.contains(':')) || trimmed == "Execution halted"
}

fn is_bibtex_or_latexmk_fatal_line(trimmed: &str) -> bool {
    trimmed.starts_with("I couldn't open database file ")
        || trimmed.starts_with("I couldn't open file name ")
        || trimmed.starts_with("Latexmk: Errors,")
}

fn is_torchrun_elastic_fatal(lower: &str) -> bool {
    lower.contains("failed (exitcode:")
        && (lower.contains("local_rank:") || lower.contains("torch/distributed/elastic/"))
}

fn has_slurmstepd_fatal(lower: &str) -> bool {
    if !lower.contains("slurmstepd") {
        return false;
    }
    const INDICATORS: [&str; 11] = [
        "error", "killed", "oom", "cancel", "limit", "signal", "exceeded", "fail", "abort",
        "terminat", "preempt",
    ];
    INDICATORS.iter().any(|needle| lower.contains(needle))
}

fn is_npm_error_line(trimmed: &str) -> bool {
    if starts_with_ascii_ci(trimmed, b"npm err!") {
        return true;
    }
    if starts_with_ascii_ci(trimmed, b"npm error") {
        return trimmed
            .as_bytes()
            .get(9)
            .is_none_or(|&b| b.is_ascii_whitespace() || matches!(b, b':' | b'!'));
    }
    false
}

fn is_python_system_exit_line(trimmed: &str) -> bool {
    trimmed == "SystemExit" || trimmed.starts_with("SystemExit:")
}

fn is_python_keyboard_interrupt_line(trimmed: &str) -> bool {
    trimmed == "KeyboardInterrupt" || trimmed.starts_with("KeyboardInterrupt:")
}

fn find_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> Option<usize> {
    let nlen = needle_lower.len();
    if nlen == 0 {
        return Some(0);
    }
    if haystack.len() < nlen {
        return None;
    }
    let first = needle_lower[0];
    let first_is_alpha = first.is_ascii_lowercase();
    let tail = &needle_lower[1..];
    let last_start = haystack.len() - nlen;
    let mut i = 0;

    if first_is_alpha {
        while i <= last_start {
            if (haystack[i] | 0x20) == first && haystack[i + 1..i + nlen].eq_ignore_ascii_case(tail)
            {
                return Some(i);
            }
            i += 1;
        }
    } else {
        while i <= last_start {
            if haystack[i] == first && haystack[i + 1..i + nlen].eq_ignore_ascii_case(tail) {
                return Some(i);
            }
            i += 1;
        }
    }

    None
}

fn contains_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    find_ascii_ci(haystack, needle_lower).is_some()
}

fn contains_alnum_word_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    let n = haystack.len();
    let m = needle_lower.len();
    if m == 0 || m > n {
        return false;
    }
    let last = n - m;
    let mut i = 0;
    while i <= last {
        if haystack[i..i + m].eq_ignore_ascii_case(needle_lower) {
            let left_ok = i == 0 || !haystack[i - 1].is_ascii_alphanumeric();
            let right_ok = i + m == n || !haystack[i + m].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn parse_torch_cpp_log_header(trimmed: &str) -> Option<(u8, &str, &str)> {
    let bytes = trimmed.as_bytes();
    if bytes.len() < 24
        || bytes[0] != b'['
        || !matches!(bytes[1], b'I' | b'W')
        || bytes[6] != b' '
        || bytes[9] != b':'
        || bytes[12] != b':'
        || bytes[15] != b'.'
    {
        return None;
    }
    if !(bytes[2..6].iter().all(u8::is_ascii_digit)
        && bytes[7..9].iter().all(u8::is_ascii_digit)
        && bytes[10..12].iter().all(u8::is_ascii_digit)
        && bytes[13..15].iter().all(u8::is_ascii_digit))
    {
        return None;
    }
    let level = bytes[1];
    let mut i = 16;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 16 {
        return None;
    }
    let ws_start = i;
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    if i == ws_start {
        return None;
    }
    let file_start = i;
    while i < bytes.len()
        && !bytes[i].is_ascii_whitespace()
        && !matches!(bytes[i], b':' | b']' | b'[')
    {
        i += 1;
    }
    if i == file_start || i >= bytes.len() || bytes[i] != b':' {
        return None;
    }
    let file_name = &trimmed[file_start..i];
    let (stem, ext) = file_name.rsplit_once('.')?;
    if stem.is_empty()
        || stem.ends_with('/')
        || ext.is_empty()
        || ext.len() > 8
        || !ext.as_bytes()[0].is_ascii_alphabetic()
        || !ext.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        return None;
    }
    i += 1;
    let line_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == line_start || i >= bytes.len() || bytes[i] != b']' {
        return None;
    }
    let after_bracket = &trimmed[i + 1..];
    if !after_bracket.starts_with(' ') {
        return None;
    }
    let payload = after_bracket.trim_start_matches(' ');
    if payload.is_empty() {
        return None;
    }
    Some((level, file_name, payload))
}

fn is_benign_torch_cpp_info_line(trimmed: &str) -> bool {
    let Some((level, _, payload)) = parse_torch_cpp_log_header(trimmed) else {
        return false;
    };
    if level != b'I' {
        return false;
    }
    let payload_bytes = payload.as_bytes();
    !contains_ascii_ci(payload_bytes, b"error")
        && !contains_ascii_ci(payload_bytes, b"fatal")
        && !contains_ascii_ci(payload_bytes, b"exception")
        && !contains_ascii_ci(payload_bytes, b"traceback")
        && !contains_alnum_word_ci(payload_bytes, b"oom")
        && !contains_alnum_word_ci(payload_bytes, b"nan")
        && !contains_alnum_word_ci(payload_bytes, b"inf")
}

fn has_fatal_process_group_nccl(trimmed: &str, lower: &str) -> bool {
    lower.contains("processgroupnccl") && !is_benign_torch_cpp_info_line(trimmed)
}

fn has_glibc_version_not_found(lower: &str) -> bool {
    (lower.contains("glibcxx_")
        || lower.contains("version `glibc")
        || lower.contains("version 'glibc"))
        && lower.contains("not found")
}

pub(crate) fn is_fatal_diagnostic_line(line: &str) -> bool {
    let (body, _) = strip_rank_prefix(line);
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return false;
    }
    if is_traceback_header(trimmed) {
        return true;
    }
    if trimmed.starts_with("FAILED ") {
        return true;
    }
    if is_pytest_assertion_diff_line(body) {
        return true;
    }
    if is_rustc_fatal_header(trimmed) {
        return true;
    }
    if is_curl_error_line(trimmed) {
        return true;
    }
    if trimmed.starts_with("ERROR collecting ")
        || is_apt_error_line(trimmed)
        || is_npm_error_line(trimmed)
        || has_conda_resolve_package_not_found(trimmed)
        || is_cargo_test_fatal_line(trimmed)
        || is_go_test_fatal_line(trimmed)
        || is_r_bioconductor_fatal_line(trimmed)
        || is_bibtex_or_latexmk_fatal_line(trimmed)
        || is_python_system_exit_line(trimmed)
        || is_python_keyboard_interrupt_line(trimmed)
    {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    let fatal_substrings = [
        "[siftrun] execution_error:",
        "[siftrun] execution_timeout:",
        "[siftrun] process exited silently",
        "[siftrun] terminated_by_signal",
        "check failed:",
        "failed_precondition:",
        "resource_exhausted:",
        "data_loss:",
        "ninja: build stopped",
        "could not override ",
        "hydra_full_error=1",
        "undefined reference to ",
        "undefined symbol:",
        "cannot find -l",
        "multiple definition of ",
        "ld returned 1 exit status",
        ": command not found",
        ": no such file or directory",
        "] no such file or directory",
        ": can't open file '",
        "is not recognized as an internal or external command",
        "no module named ",
        "cuda out of memory",
        "outofmemoryerror",
        "cuda error:",
        "cuda driver version is insufficient",
        "found no nvidia driver on your system",
        "cannot access gated repo",
        "429 too many requests",
        "an illegal memory access was encountered",
        "device-side assert triggered",
        "cublas_status_",
        "cudnn_status_",
        "out of memory",
        "oom_kill",
        "oom killed",
        "oom-killer",
        "nccl error",
        "unhandled system error",
        "unhandled cuda error",
        "watchdog caught",
        "collective operation timeout",
        "nccl communicator",
        "nccl unhandled",
        "slurmstepd: error",
        "due to time limit",
        "due to preemption",
        "due to node failure",
        "[e:onnxruntime:",
        "temporary failure in name resolution",
        "read-only file system",
        "address already in use",
        "too many open files",
        "cannot allocate memory",
        "illegal instruction",
        "connection reset by peer",
        "cancelled at",
        "killed by signal",
        "exited on signal",
        "exited with signal",
        "terminated with signal",
        "no space left on device",
        "disk quota exceeded",
        "srun: error",
        "panicked at",
        "segmentation fault",
        "bus error",
        "core dumped",
        "sigsegv",
        "sigabrt",
        "sigkill",
        "sigbus",
        "sigterm",
        "stack overflow",
        "fatal error",
        "[fatal]",
        "critical:",
        "[critical]",
        "panic:",
        "[panic]",
        "uncaught exception",
        "unhandled exception",
        "caused by:",
        "error is not recoverable",
        "unexpected end of file",
        "cannot find zipfile directory",
        "corrupt archive",
        "error response from daemon:",
        "oci runtime create failed:",
        "failed to initialize nvml:",
        "double free or corruption",
        "malloc(): ",
        "free(): invalid ",
        "munmap_chunk(): ",
        "corrupted size vs. prev_size",
        "pure virtual method called",
        "no solution found when resolving dependencies",
        "no matching distribution found for ",
    ];
    for needle in fatal_substrings {
        if lower.contains(needle) {
            return true;
        }
    }
    if is_cmake_error_line(&lower)
        || is_gnu_make_fatal_line(&lower)
        || has_fatal_process_group_nccl(trimmed, &lower)
        || has_glibc_version_not_found(&lower)
        || has_hydra_not_in_struct(&lower)
        || has_hydra_config_load_error(&lower)
        || has_assertion_failed(&lower)
        || has_fatal_colon_header(&lower)
        || has_killed_process_diagnostic(&lower)
        || is_latex_fatal_header(&lower)
        || is_cpp_terminate_line(&lower)
        || has_backend_compiler_failed(&lower)
        || is_sanitizer_fatal_line(&lower)
        || is_torchrun_elastic_fatal(&lower)
        || has_slurmstepd_fatal(&lower)
        || has_standalone_word(&lower, "floating point exception")
        || has_standalone_word(&lower, "sigfpe")
        || has_permission_denied_fatal(&lower)
        || has_shell_killed(&lower)
        || has_shell_or_bare_aborted(&lower)
        || has_fatal_signal_number(&lower)
    {
        return true;
    }
    if has_standalone_word(&lower, "panic") {
        return true;
    }
    if has_error_or_exception_class(trimmed) {
        return true;
    }
    if has_compiler_error_diagnostic(&lower) {
        return true;
    }
    has_log_level_error_prefix(&lower)
}

fn has_compiler_error_diagnostic(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let needle = ": error";
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(needle) {
        let pos = search_from + rel;
        let after_idx = pos + needle.len();
        let after = &bytes[after_idx..];
        let suffix_ok = after.starts_with(b":")
            || (after.starts_with(b"[")
                && after[1..]
                    .iter()
                    .take(16)
                    .position(|&b| b == b']')
                    .is_some_and(|close| close > 0 && after.get(close + 2) == Some(&b':')));
        if suffix_ok && has_compiler_location_before(&bytes[..pos]) {
            return true;
        }
        search_from = after_idx;
    }
    false
}

fn has_compiler_location_before(before: &[u8]) -> bool {
    if before.is_empty() {
        return false;
    }
    let path_end = if before.last() == Some(&b')') {
        let mut i = before.len() - 1;
        let digits_end = i;
        while i > 0 && before[i - 1].is_ascii_digit() {
            i -= 1;
        }
        if i == digits_end {
            return false;
        }
        if i > 0 && before[i - 1] == b',' {
            i -= 1;
            let line_end = i;
            while i > 0 && before[i - 1].is_ascii_digit() {
                i -= 1;
            }
            if i == line_end {
                return false;
            }
        }
        if i == 0 || before[i - 1] != b'(' {
            return false;
        }
        i - 1
    } else if before.last().is_some_and(u8::is_ascii_digit) {
        let mut i = before.len();
        while i > 0 && before[i - 1].is_ascii_digit() {
            i -= 1;
        }
        if i == 0 || before[i - 1] != b':' {
            return false;
        }
        let first_colon = i - 1;
        let mut j = first_colon;
        while j > 0 && before[j - 1].is_ascii_digit() {
            j -= 1;
        }
        if j < first_colon && j > 0 && before[j - 1] == b':' {
            j - 1
        } else {
            first_colon
        }
    } else {
        return false;
    };

    if path_end == 0 {
        return false;
    }
    let last_path_byte = before[path_end - 1];
    if last_path_byte.is_ascii_whitespace() || last_path_byte == b':' {
        return false;
    }
    let mut start = path_end;
    while start > 0 && !before[start - 1].is_ascii_whitespace() {
        start -= 1;
    }
    before[start..path_end]
        .iter()
        .any(|&b| b.is_ascii_alphabetic() || matches!(b, b'.' | b'/' | b'\\') || b >= 0x80)
}

fn starts_with_rustc_error_code(lower: &str) -> bool {
    let Some(rest) = lower.strip_prefix("error[") else {
        return false;
    };
    let Some(close) = rest.find(']') else {
        return false;
    };
    close > 0 && close <= 16 && rest[close + 1..].starts_with(':')
}

fn is_anomaly_diagnostic_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let anomaly_substrings = [
        "nan detected",
        "inf detected",
        "loss is nan",
        "loss is inf",
        "gradient overflow",
        "exploding gradient",
        "diverged",
        "divergence detected",
    ];
    for needle in anomaly_substrings {
        if lower.contains(needle) {
            return true;
        }
    }
    has_standalone_special_float_token(&lower)
}

fn has_log_level_error_prefix(lower: &str) -> bool {
    lower.starts_with("error:")
        || starts_with_rustc_error_code(lower)
        || lower.starts_with("[error]")
        || lower.contains(" [error] ")
        || lower.contains(" error: ")
        || lower.contains("[e ")
}

fn has_error_or_exception_class(line: &str) -> bool {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < n
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            let token = &line[start..i];
            let last_seg = token.rsplit('.').next().unwrap_or(token);
            let is_err_type = (last_seg.ends_with("Error") || last_seg.ends_with("Exception"))
                && last_seg.len() > 5;
            if is_err_type {
                let rest = &line[i..];
                if rest.is_empty() || rest.starts_with(':') || rest.starts_with('(') {
                    return true;
                }
            }
        } else {
            i += 1;
        }
    }
    false
}

fn has_standalone_word(lower: &str, word: &str) -> bool {
    let bytes = lower.as_bytes();
    let wlen = word.len();
    if bytes.len() < wlen {
        return false;
    }
    let mut pos = 0;
    while let Some(rel) = lower[pos..].find(word) {
        let idx = pos + rel;
        let left_ok = idx == 0 || !is_word_byte(bytes[idx - 1]);
        let right_idx = idx + wlen;
        let right_ok = right_idx == bytes.len() || !is_word_byte(bytes[right_idx]);
        if left_ok && right_ok {
            return true;
        }
        pos = idx + 1;
    }
    false
}

fn has_standalone_special_float_token(lower: &str) -> bool {
    for token in ["nan", "inf", "infinity"] {
        if has_standalone_word(lower, token) {
            return true;
        }
    }
    false
}

fn has_permission_denied_fatal(lower: &str) -> bool {
    if lower.contains("permission denied (publickey") {
        return true;
    }
    let needle = ": permission denied";
    let bytes = lower.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(needle) {
        let end_idx = search_from + rel + needle.len();
        if end_idx == bytes.len() || !is_word_byte(bytes[end_idx]) {
            return true;
        }
        search_from = end_idx;
    }
    false
}

fn earliest_shell_prefix_end(lower: &str) -> Option<usize> {
    const PREFIXES: [&str; 6] = ["line ", "bash:", "sh:", "pid", "task ", "task:"];
    let bytes = lower.as_bytes();
    let mut earliest: Option<usize> = None;
    for needle in PREFIXES {
        let mut search_from = 0usize;
        while let Some(rel) = lower[search_from..].find(needle) {
            let pos = search_from + rel;
            let end = pos + needle.len();
            if let Some(best) = earliest
                && end >= best
            {
                break;
            }
            let left_ok = pos == 0 || !is_word_byte(bytes[pos - 1]);
            let right_ok = if needle == "pid" {
                bytes
                    .get(end)
                    .is_some_and(|&b| matches!(b, b' ' | b':' | b'=' | b'[' | b'('))
            } else {
                true
            };
            if left_ok && right_ok {
                earliest = Some(end);
                break;
            }
            search_from = end;
        }
    }
    earliest
}

fn matches_shell_pid_termination_at(
    bytes: &[u8],
    idx: usize,
    word_len: usize,
    earliest_prefix_end: Option<usize>,
) -> bool {
    let n = bytes.len();
    let after_idx = idx + word_len;
    if idx == 0 || !matches!(bytes[idx - 1], b' ' | b'\t') {
        return false;
    }
    let after_ok = after_idx == n
        || matches!(
            bytes[after_idx],
            b' ' | b'\t' | b'.' | b',' | b':' | b';' | b'(' | b')'
        );
    if !after_ok {
        return false;
    }
    let mut digits_end = idx - 1;
    while digits_end > 0 && matches!(bytes[digits_end - 1], b' ' | b'\t') {
        digits_end -= 1;
    }
    let closing_delim = if digits_end > 0 && matches!(bytes[digits_end - 1], b']' | b')') {
        let d = bytes[digits_end - 1];
        digits_end -= 1;
        Some(d)
    } else {
        None
    };
    let mut digits_start = digits_end;
    while digits_start > 0 && bytes[digits_start - 1].is_ascii_digit() {
        digits_start -= 1;
    }
    if digits_start == digits_end {
        return false;
    }
    let nonzero_pid = bytes[digits_start..digits_end].iter().any(|&b| b != b'0');
    if !nonzero_pid {
        return false;
    }
    if let Some(close) = closing_delim {
        let expected_open = if close == b']' { b'[' } else { b'(' };
        if digits_start == 0 || bytes[digits_start - 1] != expected_open {
            return false;
        }
    }
    if digits_start == 0 {
        return true;
    }
    earliest_prefix_end.is_some_and(|end| end <= digits_start)
        && matches!(
            bytes[digits_start - 1],
            b' ' | b'\t' | b':' | b'[' | b'(' | b'='
        )
}

fn matches_shell_killed_at(bytes: &[u8], idx: usize, earliest_prefix_end: Option<usize>) -> bool {
    let n = bytes.len();
    let after_idx = idx + 6;
    if idx == 0 && (after_idx == n || bytes[after_idx..].starts_with(b" (")) {
        return true;
    }
    if after_idx == n && idx >= 2 && bytes[idx - 1] == b' ' && matches!(bytes[idx - 2], b':' | b')')
    {
        return true;
    }
    matches_shell_pid_termination_at(bytes, idx, 6, earliest_prefix_end)
}

fn has_shell_killed(lower: &str) -> bool {
    let Some(first_rel) = lower.find("killed") else {
        return false;
    };
    let bytes = lower.as_bytes();
    let earliest_prefix_end = earliest_shell_prefix_end(lower);
    let mut pos = first_rel;
    loop {
        if matches_shell_killed_at(bytes, pos, earliest_prefix_end) {
            return true;
        }
        let search_from = pos + 6;
        let Some(rel) = lower[search_from..].find("killed") else {
            return false;
        };
        pos = search_from + rel;
    }
}

fn matches_shell_aborted_at(bytes: &[u8], idx: usize, earliest_prefix_end: Option<usize>) -> bool {
    let n = bytes.len();
    let after_idx = idx + 7;
    if idx == 0 && (after_idx == n || bytes[after_idx..].starts_with(b" (")) {
        return true;
    }
    matches_shell_pid_termination_at(bytes, idx, 7, earliest_prefix_end)
}

fn has_shell_or_bare_aborted(lower: &str) -> bool {
    let Some(first_rel) = lower.find("aborted") else {
        return false;
    };
    let bytes = lower.as_bytes();
    let earliest_prefix_end = earliest_shell_prefix_end(lower);
    let mut pos = first_rel;
    loop {
        if matches_shell_aborted_at(bytes, pos, earliest_prefix_end) {
            return true;
        }
        let search_from = pos + 7;
        let Some(rel) = lower[search_from..].find("aborted") else {
            return false;
        };
        pos = search_from + rel;
    }
}

fn matches_fatal_signal_number_at(bytes: &[u8], idx: usize) -> bool {
    if !bytes[idx..].starts_with(b"signal ") {
        return false;
    }
    if idx > 0 && is_word_byte(bytes[idx - 1]) {
        return false;
    }
    let after_prefix = idx + 7;
    if after_prefix >= bytes.len() {
        return false;
    }
    let sig_len = match bytes[after_prefix] {
        b'6'..=b'9' => 1,
        b'1' if after_prefix + 1 < bytes.len() && bytes[after_prefix + 1] == b'1' => 2,
        _ => return false,
    };
    let right_idx = after_prefix + sig_len;
    right_idx == bytes.len() || !is_word_byte(bytes[right_idx])
}

fn has_fatal_signal_number(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find("signal ") {
        let pos = search_from + rel;
        if matches_fatal_signal_number_at(bytes, pos) {
            return true;
        }
        search_from = pos + 7;
    }
    false
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedSearchTerm {
    pub(crate) text: String,
    pub(crate) quoted: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TermMatchKind {
    None,
    Subtoken,
    Exact,
}

pub(crate) fn parse_structured_search_terms(query: &str) -> Vec<ParsedSearchTerm> {
    let sanitized: String = query.chars().filter(|&ch| ch != '\0').collect();
    let chars: Vec<char> = sanitized.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut terms = Vec::new();

    while i < n {
        while i < n && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        if chars[i] == '"' {
            i += 1;
            let mut phrase = String::new();
            while i < n {
                if chars[i] == '"' {
                    if i + 1 < n && chars[i + 1] == '"' {
                        phrase.push('"');
                        i += 2;
                    } else {
                        i += 1;
                        break;
                    }
                } else {
                    phrase.push(chars[i]);
                    i += 1;
                }
            }
            let trimmed = phrase.trim();
            if !trimmed.is_empty() && trimmed.chars().any(char::is_alphanumeric) {
                terms.push(ParsedSearchTerm {
                    text: trimmed.to_lowercase(),
                    quoted: true,
                });
            }
        } else {
            let mut token = String::new();
            while i < n && !chars[i].is_whitespace() && chars[i] != '"' {
                token.push(chars[i]);
                i += 1;
            }
            let trimmed = token.trim();
            if !trimmed.is_empty() && trimmed.chars().any(char::is_alphanumeric) {
                terms.push(ParsedSearchTerm {
                    text: trimmed.to_lowercase(),
                    quoted: false,
                });
            }
        }
    }

    terms
}

#[cfg(test)]
pub(crate) fn parse_search_terms(query: &str) -> Vec<String> {
    parse_structured_search_terms(query)
        .into_iter()
        .map(|term| term.text)
        .collect()
}

fn line_matches_subtoken_fallback(line_lower: &str, term: &str) -> bool {
    if term.is_empty() || term.chars().any(char::is_whitespace) {
        return false;
    }
    let mut subtoken_count = 0usize;
    for part in term
        .split(|c: char| !c.is_alphanumeric())
        .filter(|part| !part.is_empty())
    {
        if part.chars().count() < 2 || !line_lower.contains(part) {
            return false;
        }
        subtoken_count += 1;
    }
    subtoken_count >= 2
}

fn match_parsed_term(line_lower: &str, term: &ParsedSearchTerm) -> TermMatchKind {
    if term.text.is_empty() {
        return TermMatchKind::None;
    }
    if line_lower.contains(term.text.as_str()) {
        return TermMatchKind::Exact;
    }
    if !term.quoted && line_matches_subtoken_fallback(line_lower, &term.text) {
        return TermMatchKind::Subtoken;
    }
    TermMatchKind::None
}

#[cfg(test)]
pub(crate) fn line_matches_parsed_term(line_lower: &str, term: &ParsedSearchTerm) -> bool {
    match_parsed_term(line_lower, term) != TermMatchKind::None
}

#[cfg(test)]
pub(crate) fn line_matches_search_term(line_lower: &str, term: &str) -> bool {
    if term.is_empty() {
        return false;
    }
    if line_lower.contains(term) {
        return true;
    }
    line_matches_subtoken_fallback(line_lower, term)
}

struct SearchIndexedLine<'a> {
    chunk_idx: usize,
    line_idx: usize,
    seq: u64,
    stream: LogStream,
    text: &'a str,
    exact_score: usize,
    total_score: usize,
}

pub(crate) fn chunks_to_matching_line_views(
    chunks: &[LogChunkRecord],
    query: &str,
    max_lines: usize,
    max_line_bytes: usize,
) -> Vec<LogLineView> {
    if max_lines == 0 || chunks.is_empty() {
        return Vec::new();
    }
    let parsed_terms = parse_structured_search_terms(query);
    if parsed_terms.is_empty() {
        return fallback_first_lines(chunks, max_lines, max_line_bytes);
    }

    let has_non_ascii_terms = parsed_terms.iter().any(|term| !term.text.is_ascii());
    let mut per_chunk_lines: Vec<Vec<&str>> = Vec::with_capacity(chunks.len());
    let mut full_matches: Vec<SearchIndexedLine<'_>> = Vec::new();
    let mut partial_matches: Vec<SearchIndexedLine<'_>> = Vec::new();

    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let lines: Vec<&str> = chunk.content_text.lines().collect();
        for (line_idx, &line) in lines.iter().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let lower = if has_non_ascii_terms {
                line.to_lowercase()
            } else {
                line.to_ascii_lowercase()
            };
            let mut exact_score = 0usize;
            let mut total_score = 0usize;
            for term in &parsed_terms {
                match match_parsed_term(&lower, term) {
                    TermMatchKind::Exact => {
                        exact_score += 1;
                        total_score += 1;
                    }
                    TermMatchKind::Subtoken => {
                        total_score += 1;
                    }
                    TermMatchKind::None => {}
                }
            }
            if total_score == parsed_terms.len() {
                full_matches.push(SearchIndexedLine {
                    chunk_idx,
                    line_idx,
                    seq: chunk.seq,
                    stream: chunk.stream,
                    text: line,
                    exact_score,
                    total_score,
                });
            } else if total_score > 0 {
                partial_matches.push(SearchIndexedLine {
                    chunk_idx,
                    line_idx,
                    seq: chunk.seq,
                    stream: chunk.stream,
                    text: line,
                    exact_score,
                    total_score,
                });
            }
        }
        per_chunk_lines.push(lines);
    }

    if full_matches.is_empty() && partial_matches.is_empty() {
        return fallback_first_lines(chunks, max_lines, max_line_bytes);
    }

    full_matches.sort_by(|a, b| {
        b.exact_score
            .cmp(&a.exact_score)
            .then_with(|| a.chunk_idx.cmp(&b.chunk_idx))
            .then_with(|| a.line_idx.cmp(&b.line_idx))
    });

    partial_matches.sort_by(|a, b| {
        b.total_score
            .cmp(&a.total_score)
            .then_with(|| b.exact_score.cmp(&a.exact_score))
            .then_with(|| a.chunk_idx.cmp(&b.chunk_idx))
            .then_with(|| a.line_idx.cmp(&b.line_idx))
    });

    let mut selected: Vec<LogLineView> = Vec::with_capacity(max_lines);
    let mut seen: HashSet<(usize, usize)> = HashSet::new();
    let mut anchor_positions: Vec<(usize, usize)> = Vec::new();

    for item in full_matches.into_iter().chain(partial_matches) {
        if selected.len() >= max_lines {
            return selected;
        }
        if seen.insert((item.chunk_idx, item.line_idx)) {
            anchor_positions.push((item.chunk_idx, item.line_idx));
            selected.push(LogLineView {
                seq: item.seq,
                stream: item.stream,
                text: truncate_line_around_match(item.text, &parsed_terms, max_line_bytes),
            });
        }
    }

    for (chunk_idx, line_idx) in anchor_positions {
        if selected.len() >= max_lines {
            break;
        }
        let chunk = &chunks[chunk_idx];
        let lines = &per_chunk_lines[chunk_idx];
        let neighbors = [line_idx.checked_sub(1), line_idx.checked_add(1)];
        for neighbor_opt in neighbors {
            if selected.len() >= max_lines {
                break;
            }
            let Some(neighbor_idx) = neighbor_opt else {
                continue;
            };
            let Some(&neighbor_text) = lines.get(neighbor_idx) else {
                continue;
            };
            if neighbor_text.trim().is_empty() {
                continue;
            }
            if seen.insert((chunk_idx, neighbor_idx)) {
                selected.push(LogLineView {
                    seq: chunk.seq,
                    stream: chunk.stream,
                    text: truncate_utf8_bytes(neighbor_text, max_line_bytes),
                });
            }
        }
    }

    selected
}

fn fallback_first_lines(
    chunks: &[LogChunkRecord],
    max_lines: usize,
    max_line_bytes: usize,
) -> Vec<LogLineView> {
    let mut lines = Vec::new();
    for chunk in chunks {
        if chunk.content_text.is_empty() {
            continue;
        }
        for line in chunk.content_text.lines() {
            if lines.len() >= max_lines {
                return lines;
            }
            lines.push(LogLineView {
                seq: chunk.seq,
                stream: chunk.stream,
                text: truncate_utf8_bytes(line, max_line_bytes),
            });
        }
    }
    lines
}

fn map_lower_byte_offset_to_original(line: &str, lower_target_byte: usize) -> Option<usize> {
    let mut lower_bytes = 0usize;
    for (orig_byte_idx, ch) in line.char_indices() {
        if lower_bytes >= lower_target_byte {
            return Some(orig_byte_idx);
        }
        for lc in ch.to_lowercase() {
            lower_bytes = lower_bytes.saturating_add(lc.len_utf8());
        }
    }
    if lower_bytes >= lower_target_byte {
        Some(line.len())
    } else {
        None
    }
}

pub(crate) fn truncate_line_around_match(
    line: &str,
    terms: &[ParsedSearchTerm],
    max_bytes: usize,
) -> String {
    if line.len() <= max_bytes {
        return line.to_owned();
    }
    let has_non_ascii_terms = terms.iter().any(|term| !term.text.is_ascii());
    let lower = if has_non_ascii_terms {
        line.to_lowercase()
    } else {
        line.to_ascii_lowercase()
    };
    let earliest_match = terms.iter().filter_map(|term| {
        if let Some(pos) = lower.find(term.text.as_str()) {
            return Some(pos);
        }
        if term.quoted || !line_matches_subtoken_fallback(&lower, &term.text) {
            return None;
        }
        term.text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|part| !part.is_empty())
            .filter_map(|part| lower.find(part))
            .min()
    });
    let Some(lower_match_pos) = earliest_match.min() else {
        return truncate_utf8_bytes(line, max_bytes);
    };
    let match_pos = if has_non_ascii_terms {
        let Some(mapped) = map_lower_byte_offset_to_original(line, lower_match_pos) else {
            return truncate_utf8_bytes(line, max_bytes);
        };
        mapped
    } else {
        lower_match_pos
    };
    if match_pos >= line.len() || !line.is_char_boundary(match_pos) {
        return truncate_utf8_bytes(line, max_bytes);
    }
    if match_pos.saturating_add(64) <= max_bytes {
        return truncate_utf8_bytes(line, max_bytes);
    }
    let prefix = "...";
    if max_bytes <= prefix.len() {
        return truncate_utf8_bytes(line, max_bytes);
    }
    let lead = max_bytes / 4;
    let mut start = match_pos.saturating_sub(lead);
    while start < line.len() && !line.is_char_boundary(start) {
        start += 1;
    }
    if start == 0 || start >= line.len() {
        return truncate_utf8_bytes(line, max_bytes);
    }
    let body_cap = max_bytes.saturating_sub(prefix.len());
    let slice = truncate_utf8_bytes(&line[start..], body_cap);
    format!("{prefix}{slice}")
}

pub(crate) fn truncate_fatal_line_head_tail(input: &str, max_bytes: usize) -> String {
    const SEP: &str = " ... ";
    if input.len() <= max_bytes {
        return input.to_owned();
    }
    if max_bytes < 64 {
        return truncate_utf8_bytes(input, max_bytes);
    }
    let available = max_bytes - SEP.len();
    let head_budget = (available / 100) * 35 + (available % 100) * 35 / 100;
    let mut head_end = head_budget.min(input.len());
    while head_end > 0 && !input.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let head = &input[..head_end];
    let tail_budget = available.saturating_sub(head.len());
    let mut tail_start = input.len().saturating_sub(tail_budget);
    while tail_start < input.len() && !input.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let tail = &input[tail_start..];
    format!("{head}{SEP}{tail}")
}
