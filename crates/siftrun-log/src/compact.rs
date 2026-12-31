use std::collections::HashMap;

use crate::diagnostic::analyze_diagnostics;

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompactionConfig {
    pub context_before_fatal: usize,
    pub context_after_fatal: usize,
    pub min_consecutive_template_run: usize,
    pub min_interleaved_template_occurrences: usize,
    pub max_exact_protected_repeats: usize,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            context_before_fatal: 2,
            context_after_fatal: 3,
            min_consecutive_template_run: 3,
            min_interleaved_template_occurrences: 4,
            max_exact_protected_repeats: 12,
        }
    }
}

pub(crate) struct CompactedOutput {
    pub(crate) text: String,
    pub(crate) line_count: usize,
    pub(crate) has_fatal_trace: bool,
}

enum PassItem {
    Line {
        text: String,
        template: String,
        protected: bool,
    },
    Marker {
        count: usize,
    },
}

pub(crate) fn compact_lines<S: AsRef<str>>(
    lines: &[S],
    config: &CompactionConfig,
) -> CompactedOutput {
    if lines.is_empty() {
        return CompactedOutput {
            text: String::new(),
            line_count: 0,
            has_fatal_trace: false,
        };
    }

    let diag = analyze_diagnostics(
        lines,
        config.context_before_fatal,
        config.context_after_fatal,
    );

    let pass_a = fold_consecutive(lines, &diag.protected_lines, config);
    let compacted_lines = fold_interleaved(pass_a, config.min_interleaved_template_occurrences);
    let line_count = compacted_lines.len();
    let text = compacted_lines.join("\n");

    CompactedOutput {
        text,
        line_count,
        has_fatal_trace: diag.has_fatal_trace,
    }
}

fn fold_consecutive<S: AsRef<str>>(
    lines: &[S],
    protected: &[bool],
    config: &CompactionConfig,
) -> Vec<PassItem> {
    let n = lines.len();
    let mut out = Vec::with_capacity(n.min(256));
    let mut cur_tmpl = String::with_capacity(128);
    let mut next_tmpl = String::with_capacity(128);
    let mut cached_idx: Option<usize> = None;
    let mut i = 0;

    while i < n {
        let head = lines[i].as_ref();
        if protected[i] {
            cached_idx = None;
            let mut j = i + 1;
            while j < n && protected[j] && lines[j].as_ref() == head {
                j += 1;
            }
            let run_len = j - i;
            if run_len > config.max_exact_protected_repeats {
                out.push(PassItem::Line {
                    text: head.to_owned(),
                    template: String::new(),
                    protected: true,
                });
                out.push(PassItem::Marker { count: run_len - 1 });
            } else {
                for line_item in &lines[i..j] {
                    out.push(PassItem::Line {
                        text: line_item.as_ref().to_owned(),
                        template: String::new(),
                        protected: true,
                    });
                }
            }
            i = j;
            continue;
        }

        let mut exact_end = i + 1;
        while exact_end < n && !protected[exact_end] && lines[exact_end].as_ref() == head {
            exact_end += 1;
        }
        let exact_len = exact_end - i;

        if cached_idx != Some(i) {
            line_template_into(head, &mut cur_tmpl);
        }

        let mut tmpl_end = exact_end;
        let mut next_cached_idx: Option<usize> = None;
        while tmpl_end < n && !protected[tmpl_end] {
            let candidate = lines[tmpl_end].as_ref();
            if candidate == lines[tmpl_end - 1].as_ref() {
                tmpl_end += 1;
                continue;
            }
            line_template_into(candidate, &mut next_tmpl);
            if next_tmpl == cur_tmpl {
                tmpl_end += 1;
            } else {
                next_cached_idx = Some(tmpl_end);
                break;
            }
        }
        let tmpl_len = tmpl_end - i;

        if exact_len == tmpl_len {
            if exact_len >= 3 || (exact_len == 2 && head.len() > 14) {
                out.push(PassItem::Line {
                    text: head.to_owned(),
                    template: cur_tmpl.clone(),
                    protected: false,
                });
                out.push(PassItem::Marker {
                    count: exact_len - 1,
                });
            } else {
                for line_item in &lines[i..exact_end] {
                    out.push(PassItem::Line {
                        text: line_item.as_ref().to_owned(),
                        template: cur_tmpl.clone(),
                        protected: false,
                    });
                }
            }
        } else if tmpl_len >= config.min_consecutive_template_run {
            out.push(PassItem::Line {
                text: head.to_owned(),
                template: cur_tmpl.clone(),
                protected: false,
            });
            let tail = lines[tmpl_end - 1].as_ref();
            if tail == head {
                out.push(PassItem::Marker {
                    count: tmpl_len - 1,
                });
            } else {
                out.push(PassItem::Marker {
                    count: tmpl_len - 2,
                });
                out.push(PassItem::Line {
                    text: tail.to_owned(),
                    template: cur_tmpl.clone(),
                    protected: false,
                });
            }
        } else {
            for line_item in &lines[i..tmpl_end] {
                out.push(PassItem::Line {
                    text: line_item.as_ref().to_owned(),
                    template: cur_tmpl.clone(),
                    protected: false,
                });
            }
        }

        if let Some(next_i) = next_cached_idx {
            std::mem::swap(&mut cur_tmpl, &mut next_tmpl);
            cached_idx = Some(next_i);
        } else {
            cached_idx = None;
        }
        i = tmpl_end;
    }

    out
}

fn fold_interleaved(items: Vec<PassItem>, min_occurrences: usize) -> Vec<String> {
    let mut unprotected_count = 0usize;
    for item in &items {
        if matches!(
            item,
            PassItem::Line {
                protected: false,
                ..
            }
        ) {
            unprotected_count += 1;
        }
    }

    if unprotected_count < min_occurrences {
        let mut out = Vec::with_capacity(items.len());
        let mut pending_suppressed: usize = 0;
        for item in items {
            match item {
                PassItem::Marker { count } => {
                    pending_suppressed = pending_suppressed.saturating_add(count);
                }
                PassItem::Line { text, .. } => {
                    if pending_suppressed > 0 {
                        out.push(format!("[repeated {pending_suppressed}x]"));
                        pending_suppressed = 0;
                    }
                    out.push(text);
                }
            }
        }
        if pending_suppressed > 0 {
            out.push(format!("[repeated {pending_suppressed}x]"));
        }
        return out;
    }

    let mut stats: HashMap<&str, (usize, usize, usize)> =
        HashMap::with_capacity(unprotected_count.min(256));
    for (idx, item) in items.iter().enumerate() {
        if let PassItem::Line {
            template,
            protected: false,
            ..
        } = item
        {
            stats
                .entry(template.as_str())
                .and_modify(|entry| {
                    entry.0 += 1;
                    entry.2 = idx;
                })
                .or_insert((1, idx, idx));
        }
    }

    let mut keep_flags = vec![false; items.len()];
    for (idx, item) in items.iter().enumerate() {
        if let PassItem::Line {
            template,
            protected,
            ..
        } = item
        {
            keep_flags[idx] = if *protected {
                true
            } else if let Some(&(count, first_idx, last_idx)) = stats.get(template.as_str()) {
                count < min_occurrences || idx == first_idx || idx == last_idx
            } else {
                true
            };
        }
    }
    drop(stats);

    let mut out = Vec::with_capacity(items.len().min(256));
    let mut pending_suppressed: usize = 0;

    for (idx, item) in items.into_iter().enumerate() {
        match item {
            PassItem::Marker { count } => {
                pending_suppressed = pending_suppressed.saturating_add(count);
            }
            PassItem::Line { text, .. } => {
                if keep_flags[idx] {
                    if pending_suppressed > 0 {
                        out.push(format!("[repeated {pending_suppressed}x]"));
                        pending_suppressed = 0;
                    }
                    out.push(text);
                } else {
                    pending_suppressed = pending_suppressed.saturating_add(1);
                }
            }
        }
    }

    if pending_suppressed > 0 {
        out.push(format!("[repeated {pending_suppressed}x]"));
    }

    out
}

pub(crate) fn line_template_into(line: &str, out: &mut String) {
    out.clear();
    if out.capacity() < line.len() {
        out.reserve(line.len() - out.capacity());
    }

    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut span_start = 0;

    while i < len {
        let b = bytes[i];

        if b == b'=' || b == b'#' || (b == 0xE2 && is_utf8_progress_bar_at(bytes, i)) {
            if span_start < i {
                out.push_str(&line[span_start..i]);
            }
            let first_len = progress_bar_char_len_at(bytes, i);
            let first_slice = &line[i..i + first_len];
            let mut run = 1usize;
            i += first_len;
            while i < len {
                let next_len = progress_bar_char_len_at(bytes, i);
                if next_len > 0 {
                    run += 1;
                    i += next_len;
                } else {
                    break;
                }
            }
            if run >= 3 {
                out.push_str("<B>");
            } else {
                for _ in 0..run {
                    out.push_str(first_slice);
                }
            }
            span_start = i;
            continue;
        }

        if b == b'0' && i + 1 < len && matches!(bytes[i + 1], b'x' | b'X') {
            if span_start < i {
                out.push_str(&line[span_start..i]);
            }
            let mut j = i + 2;
            while j < len && bytes[j].is_ascii_hexdigit() {
                j += 1;
            }
            if j - (i + 2) >= 2 {
                out.push_str("<H>");
            } else {
                out.push_str(&line[i..j]);
            }
            i = j;
            span_start = i;
            continue;
        }

        if b.is_ascii_digit() {
            if span_start < i {
                out.push_str(&line[span_start..i]);
            }
            i = scan_number_token_bytes(bytes, i + 1);
            out.push_str("<N>");
            span_start = i;
            continue;
        }

        if (b == b'+' || b == b'-') && i + 1 < len && bytes[i + 1].is_ascii_digit() {
            let prev_byte = if i > span_start {
                Some(bytes[i - 1])
            } else {
                out.as_bytes().last().copied()
            };
            let prev_is_alnum =
                prev_byte.is_some_and(|pb| pb.is_ascii_alphanumeric() || pb == b'_');
            if !prev_is_alnum {
                if span_start < i {
                    out.push_str(&line[span_start..i]);
                }
                i = scan_number_token_bytes(bytes, i + 1);
                out.push_str("<N>");
                span_start = i;
                continue;
            }
        }

        i += 1;
    }

    if span_start < len {
        out.push_str(&line[span_start..len]);
    }
}

fn scan_number_token_bytes(bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    while i < len && bytes[i].is_ascii_digit() {
        i += 1;
    }

    if i + 1 < len && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        i += 2;
        while i < len && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }

    if i < len && matches!(bytes[i], b'e' | b'E') {
        let mut exp_i = i + 1;
        if exp_i < len && matches!(bytes[exp_i], b'+' | b'-') {
            exp_i += 1;
        }
        if exp_i < len && bytes[exp_i].is_ascii_digit() {
            i = exp_i + 1;
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
    }

    if i < len && bytes[i] == b'%' {
        i += 1;
    }

    i
}

#[inline]
fn is_utf8_progress_bar_at(bytes: &[u8], idx: usize) -> bool {
    if idx + 2 >= bytes.len() || bytes[idx] != 0xE2 {
        return false;
    }
    let b1 = bytes[idx + 1];
    let b2 = bytes[idx + 2];
    (b1 == 0x94 && b2 == 0x81) || (b1 == 0x96 && (0x80..=0x9F).contains(&b2))
}

#[inline]
fn progress_bar_char_len_at(bytes: &[u8], idx: usize) -> usize {
    let b = bytes[idx];
    if b == b'=' || b == b'#' {
        1
    } else if b == 0xE2 && is_utf8_progress_bar_at(bytes, idx) {
        3
    } else {
        0
    }
}
