use std::collections::HashSet;

use siftrun_core::{
    ArtifactRef, CompressionStats, ExperimentId, LogAndMetricsData, LogChunkRecord, LogLineView,
    LogQueryMode, LogStream, MAX_ENVELOPE_BYTES, MAX_ID_LEN, MetricPointView, MetricRecord,
    truncate_utf8_bytes,
};

pub(crate) const SUMMARY_MAX_METRICS: usize = 12;
pub(crate) const SUMMARY_METRIC_SCAN_LIMIT: u32 = 4_096;
pub(crate) const SUMMARY_CHUNK_SCAN_MIN_LIMIT: u32 = 100;

const SUMMARY_ENVELOPE_FRAME_RESERVE_BYTES: usize = 140 + MAX_ID_LEN;
const SUMMARY_SAFETY_MARGIN_BYTES: usize = 48;
const SUMMARY_MIN_DIAGNOSTIC_LOG_BUDGET_BYTES: usize = 1_400;
const SUMMARY_MIN_FALLBACK_LINE_BYTES: usize = 96;
const SUMMARY_FATAL_LINE_MAX_BYTES: usize = 512;
const SUMMARY_CONTEXT_LINE_MAX_BYTES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SummaryLineTier {
    FatalStderr,
    FatalStdoutOrChunk,
    OtherStderr,
    AnomalyStdout,
    ContextStdout,
}

pub(crate) struct SummaryAssemblyInput<'a> {
    pub(crate) exp_id: &'a ExperimentId,
    pub(crate) compression: &'a CompressionStats,
    pub(crate) chunks: &'a [LogChunkRecord],
    pub(crate) metric_records: &'a [MetricRecord],
    pub(crate) artifact_ref: Option<&'a ArtifactRef>,
    pub(crate) line_limit: usize,
    pub(crate) metric_limit: usize,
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

    let max_data_bytes = MAX_ENVELOPE_BYTES
        .saturating_sub(SUMMARY_ENVELOPE_FRAME_RESERVE_BYTES + SUMMARY_SAFETY_MARGIN_BYTES);
    let mut base_bytes = measure_summary_base_bytes(
        input.exp_id,
        input.compression,
        &metrics,
        anomalies_detected,
        input.artifact_ref,
    );

    if has_high_priority_diagnostics {
        while max_data_bytes.saturating_sub(base_bytes) < SUMMARY_MIN_DIAGNOSTIC_LOG_BUDGET_BYTES {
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
            );
        }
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

    if selected.len() < cap {
        let mut seen_latest_names: HashSet<&str> = HashSet::new();
        for record in records.iter().rev() {
            if !seen_latest_names.insert(record.name.as_str()) {
                continue;
            }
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

    let views = selected.into_iter().map(metric_record_to_view).collect();
    (views, anomalies_detected)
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
) -> usize {
    let skeleton = LogAndMetricsData {
        exp_id: exp_id.clone(),
        mode: LogQueryMode::Summary,
        compression: compression.clone(),
        log_lines: Vec::new(),
        metrics: metrics.to_vec(),
        anomalies_detected,
        artifact_ref: artifact_ref.cloned(),
    };
    serde_json::to_string(&skeleton).map_or(MAX_ENVELOPE_BYTES, |s| s.len())
}

struct TieredSummaryLines {
    fatal_stderr: Vec<LogLineView>,
    fatal_stdout_or_chunk: Vec<LogLineView>,
    other_stderr: Vec<LogLineView>,
    anomaly_stdout: Vec<LogLineView>,
    context_stdout: Vec<LogLineView>,
}

fn classify_chunk_lines(chunks: &[LogChunkRecord]) -> TieredSummaryLines {
    let mut tiered = TieredSummaryLines {
        fatal_stderr: Vec::new(),
        fatal_stdout_or_chunk: Vec::new(),
        other_stderr: Vec::new(),
        anomaly_stdout: Vec::new(),
        context_stdout: Vec::new(),
    };

    for chunk in chunks {
        if chunk.content_text.is_empty() {
            continue;
        }
        let mut in_traceback = false;
        for raw_line in chunk.content_text.lines() {
            if raw_line.trim().is_empty() {
                in_traceback = false;
                continue;
            }
            let starts_tb = is_traceback_header(raw_line);
            let direct_fatal = is_fatal_diagnostic_line(raw_line);
            let is_fatal = if starts_tb {
                in_traceback = true;
                true
            } else if in_traceback {
                if is_stack_frame_or_continuation(raw_line) {
                    true
                } else if direct_fatal {
                    in_traceback = false;
                    true
                } else {
                    in_traceback = false;
                    false
                }
            } else {
                direct_fatal
            };

            let tier = classify_line_tier(chunk.stream, chunk.has_fatal_trace, is_fatal, raw_line);
            let max_line_bytes = match tier {
                SummaryLineTier::FatalStderr
                | SummaryLineTier::FatalStdoutOrChunk
                | SummaryLineTier::OtherStderr => SUMMARY_FATAL_LINE_MAX_BYTES,
                SummaryLineTier::AnomalyStdout | SummaryLineTier::ContextStdout => {
                    SUMMARY_CONTEXT_LINE_MAX_BYTES
                }
            };
            let view = LogLineView {
                seq: chunk.seq,
                stream: chunk.stream,
                text: truncate_utf8_bytes(raw_line, max_line_bytes),
            };
            match tier {
                SummaryLineTier::FatalStderr => tiered.fatal_stderr.push(view),
                SummaryLineTier::FatalStdoutOrChunk => tiered.fatal_stdout_or_chunk.push(view),
                SummaryLineTier::OtherStderr => tiered.other_stderr.push(view),
                SummaryLineTier::AnomalyStdout => tiered.anomaly_stdout.push(view),
                SummaryLineTier::ContextStdout => tiered.context_stdout.push(view),
            }
        }
    }

    tiered
}

fn classify_line_tier(
    stream: LogStream,
    chunk_has_fatal_trace: bool,
    is_fatal: bool,
    line: &str,
) -> SummaryLineTier {
    if stream == LogStream::Stderr && is_fatal {
        SummaryLineTier::FatalStderr
    } else if is_fatal || chunk_has_fatal_trace {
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

    for (bucket, allow_fallback_truncate) in buckets {
        if selected.len() >= max_lines || used_bytes >= byte_budget {
            break;
        }
        append_tier_bucket(
            &mut selected,
            &mut used_bytes,
            bucket,
            max_lines,
            byte_budget,
            allow_fallback_truncate,
        );
    }

    selected
}

fn append_tier_bucket(
    selected: &mut Vec<LogLineView>,
    used_bytes: &mut usize,
    bucket: Vec<LogLineView>,
    max_lines: usize,
    byte_budget: usize,
    allow_fallback_truncate: bool,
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
    let full_bucket_bytes = costs.iter().enumerate().fold(0usize, |acc, (idx, &cost)| {
        let sep = usize::from(idx > 0 || existing_offset > 0);
        acc.saturating_add(cost).saturating_add(sep)
    });

    if bucket.len() <= rem_lines && full_bucket_bytes <= rem_bytes {
        selected.extend(bucket);
        *used_bytes = used_bytes.saturating_add(full_bucket_bytes);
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

    if tail_indices.is_empty()
        && allow_fallback_truncate
        && rem_bytes >= SUMMARY_MIN_FALLBACK_LINE_BYTES
        && let Some(last) = bucket.last()
    {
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

fn serialized_line_bytes(view: &LogLineView) -> usize {
    serde_json::to_string(view).map_or_else(|_| view.text.len().saturating_add(64), |s| s.len())
}

fn is_traceback_header(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("Traceback (most recent call last):")
        || trimmed.starts_with("Traceback (")
        || trimmed.starts_with("stack backtrace:")
        || trimmed.starts_with("During handling of the above exception")
        || trimmed.starts_with("The above exception was the direct cause")
}

fn is_stack_frame_or_continuation(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    if line.starts_with("  File \"")
        || line.starts_with("\tFile \"")
        || trimmed.starts_with("File \"")
        || trimmed.starts_with("at ")
        || trimmed.starts_with("Caused by:")
    {
        return true;
    }
    if (line.starts_with("    ") || line.starts_with('\t')) && !trimmed.is_empty() {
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

fn is_fatal_diagnostic_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    if is_traceback_header(trimmed) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    let fatal_substrings = [
        "cuda out of memory",
        "outofmemoryerror",
        "cuda error:",
        "cublas_status_",
        "cudnn_status_",
        "out of memory",
        "oom_kill",
        "oom killed",
        "oom-killer",
        "nccl error",
        "watchdog caught",
        "collective operation timeout",
        "processgroupnccl",
        "nccl communicator",
        "nccl unhandled",
        "slurmstepd: error",
        "due to time limit",
        "cancelled at",
        "killed by signal",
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
        "fatal:",
        "[fatal]",
        "critical:",
        "[critical]",
        "panic:",
        "[panic]",
        "uncaught exception",
        "unhandled exception",
        "caused by:",
    ];
    for needle in fatal_substrings {
        if lower.contains(needle) {
            return true;
        }
    }
    if has_standalone_word(&lower, "panic") {
        return true;
    }
    if has_error_or_exception_class(trimmed) {
        return true;
    }
    has_log_level_error_prefix(&lower)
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

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub(crate) fn parse_search_terms(query: &str) -> Vec<String> {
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
                terms.push(trimmed.to_ascii_lowercase());
            }
        } else {
            let mut token = String::new();
            while i < n && !chars[i].is_whitespace() && chars[i] != '"' {
                token.push(chars[i]);
                i += 1;
            }
            let trimmed = token.trim();
            if !trimmed.is_empty() && trimmed.chars().any(char::is_alphanumeric) {
                terms.push(trimmed.to_ascii_lowercase());
            }
        }
    }

    terms
}

pub(crate) fn line_matches_search_term(line_lower: &str, term: &str) -> bool {
    if term.is_empty() {
        return false;
    }
    if line_lower.contains(term) {
        return true;
    }
    let mut subtokens = term
        .split(|c: char| !c.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .peekable();
    if subtokens.peek().is_none() {
        return false;
    }
    subtokens.all(|part| line_lower.contains(part))
}

struct SearchIndexedLine<'a> {
    chunk_idx: usize,
    line_idx: usize,
    seq: u64,
    stream: LogStream,
    text: &'a str,
    score: usize,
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
    let terms = parse_search_terms(query);
    if terms.is_empty() {
        return fallback_first_lines(chunks, max_lines, max_line_bytes);
    }

    let mut per_chunk_lines: Vec<Vec<&str>> = Vec::with_capacity(chunks.len());
    let mut full_matches: Vec<SearchIndexedLine<'_>> = Vec::new();
    let mut partial_matches: Vec<SearchIndexedLine<'_>> = Vec::new();

    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let lines: Vec<&str> = chunk.content_text.lines().collect();
        for (line_idx, &line) in lines.iter().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let lower = line.to_ascii_lowercase();
            let score = terms
                .iter()
                .filter(|term| line_matches_search_term(&lower, term))
                .count();
            if score == terms.len() {
                full_matches.push(SearchIndexedLine {
                    chunk_idx,
                    line_idx,
                    seq: chunk.seq,
                    stream: chunk.stream,
                    text: line,
                    score,
                });
            } else if score > 0 {
                partial_matches.push(SearchIndexedLine {
                    chunk_idx,
                    line_idx,
                    seq: chunk.seq,
                    stream: chunk.stream,
                    text: line,
                    score,
                });
            }
        }
        per_chunk_lines.push(lines);
    }

    if full_matches.is_empty() && partial_matches.is_empty() {
        return fallback_first_lines(chunks, max_lines, max_line_bytes);
    }

    partial_matches.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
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
                text: truncate_line_around_match(item.text, &terms, max_line_bytes),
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

fn truncate_line_around_match(line: &str, terms: &[String], max_bytes: usize) -> String {
    if line.len() <= max_bytes {
        return line.to_owned();
    }
    let lower = line.to_ascii_lowercase();
    let earliest_match = terms.iter().filter_map(|term| {
        if let Some(pos) = lower.find(term.as_str()) {
            return Some(pos);
        }
        term.split(|c: char| !c.is_alphanumeric())
            .filter(|part| !part.is_empty())
            .filter_map(|part| lower.find(part))
            .min()
    });
    let Some(match_pos) = earliest_match.min() else {
        return truncate_utf8_bytes(line, max_bytes);
    };
    if match_pos.saturating_add(64) <= max_bytes {
        return truncate_utf8_bytes(line, max_bytes);
    }
    let lead = max_bytes / 4;
    let mut start = match_pos.saturating_sub(lead);
    while start < line.len() && !line.is_char_boundary(start) {
        start += 1;
    }
    if start == 0 {
        return truncate_utf8_bytes(line, max_bytes);
    }
    let prefix = "...";
    let body_cap = max_bytes.saturating_sub(prefix.len());
    let slice = truncate_utf8_bytes(&line[start..], body_cap);
    format!("{prefix}{slice}")
}
