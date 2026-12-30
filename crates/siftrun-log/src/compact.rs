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

pub(crate) fn compact_lines(lines: &[String], config: &CompactionConfig) -> CompactedOutput {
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
    let templates: Vec<String> = lines.iter().map(|line| line_template(line)).collect();

    let pass_a = fold_consecutive(lines, &templates, &diag.protected_lines, config);
    let compacted_lines = fold_interleaved(pass_a, config.min_interleaved_template_occurrences);
    let line_count = compacted_lines.len();
    let text = compacted_lines.join("\n");

    CompactedOutput {
        text,
        line_count,
        has_fatal_trace: diag.has_fatal_trace,
    }
}

fn fold_consecutive(
    lines: &[String],
    templates: &[String],
    protected: &[bool],
    config: &CompactionConfig,
) -> Vec<PassItem> {
    let n = lines.len();
    let mut out = Vec::with_capacity(n.min(256));
    let mut i = 0;

    while i < n {
        if protected[i] {
            let mut j = i + 1;
            while j < n && protected[j] && lines[j] == lines[i] {
                j += 1;
            }
            let run_len = j - i;
            if run_len > config.max_exact_protected_repeats {
                out.push(PassItem::Line {
                    text: lines[i].clone(),
                    template: templates[i].clone(),
                    protected: true,
                });
                out.push(PassItem::Marker { count: run_len - 1 });
            } else {
                for k in i..j {
                    out.push(PassItem::Line {
                        text: lines[k].clone(),
                        template: templates[k].clone(),
                        protected: true,
                    });
                }
            }
            i = j;
            continue;
        }

        let mut exact_end = i + 1;
        while exact_end < n && !protected[exact_end] && lines[exact_end] == lines[i] {
            exact_end += 1;
        }
        let exact_len = exact_end - i;

        let mut tmpl_end = exact_end;
        while tmpl_end < n && !protected[tmpl_end] && templates[tmpl_end] == templates[i] {
            tmpl_end += 1;
        }
        let tmpl_len = tmpl_end - i;

        if exact_len == tmpl_len {
            if exact_len >= 3 || (exact_len == 2 && lines[i].len() > 14) {
                out.push(PassItem::Line {
                    text: lines[i].clone(),
                    template: templates[i].clone(),
                    protected: false,
                });
                out.push(PassItem::Marker {
                    count: exact_len - 1,
                });
            } else {
                for k in i..exact_end {
                    out.push(PassItem::Line {
                        text: lines[k].clone(),
                        template: templates[k].clone(),
                        protected: false,
                    });
                }
            }
            i = exact_end;
            continue;
        }

        if tmpl_len >= config.min_consecutive_template_run {
            out.push(PassItem::Line {
                text: lines[i].clone(),
                template: templates[i].clone(),
                protected: false,
            });
            if lines[tmpl_end - 1] == lines[i] {
                out.push(PassItem::Marker {
                    count: tmpl_len - 1,
                });
            } else {
                out.push(PassItem::Marker {
                    count: tmpl_len - 2,
                });
                out.push(PassItem::Line {
                    text: lines[tmpl_end - 1].clone(),
                    template: templates[tmpl_end - 1].clone(),
                    protected: false,
                });
            }
        } else {
            for k in i..tmpl_end {
                out.push(PassItem::Line {
                    text: lines[k].clone(),
                    template: templates[k].clone(),
                    protected: false,
                });
            }
        }
        i = tmpl_end;
    }

    out
}

fn fold_interleaved(items: Vec<PassItem>, min_occurrences: usize) -> Vec<String> {
    let mut stats: HashMap<String, (usize, usize, usize)> = HashMap::new();
    for (idx, item) in items.iter().enumerate() {
        if let PassItem::Line {
            template,
            protected: false,
            ..
        } = item
        {
            stats
                .entry(template.clone())
                .and_modify(|entry| {
                    entry.0 += 1;
                    entry.2 = idx;
                })
                .or_insert((1, idx, idx));
        }
    }

    let mut out = Vec::with_capacity(items.len().min(256));
    let mut pending_suppressed: usize = 0;

    for (idx, item) in items.into_iter().enumerate() {
        match item {
            PassItem::Marker { count } => {
                pending_suppressed = pending_suppressed.saturating_add(count);
            }
            PassItem::Line {
                text,
                template,
                protected,
            } => {
                let keep = if protected {
                    true
                } else if let Some(&(count, first_idx, last_idx)) = stats.get(&template) {
                    count < min_occurrences || idx == first_idx || idx == last_idx
                } else {
                    true
                };

                if keep {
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

pub(crate) fn line_template(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();

    while let Some(ch) = chars.next() {
        if is_progress_bar_char(ch) {
            let mut run = 1usize;
            while let Some(&next) = chars.peek() {
                if is_progress_bar_char(next) {
                    let _ = chars.next();
                    run += 1;
                } else {
                    break;
                }
            }
            if run >= 3 {
                out.push_str("<B>");
            } else {
                for _ in 0..run {
                    out.push(ch);
                }
            }
            continue;
        }

        if ch == '0' && matches!(chars.peek(), Some('x' | 'X')) {
            let mut hex_buf = String::from("0");
            if let Some(x_ch) = chars.next() {
                hex_buf.push(x_ch);
            }
            let mut hex_digits = 0usize;
            while let Some(&next) = chars.peek() {
                if next.is_ascii_hexdigit() {
                    hex_buf.push(next);
                    let _ = chars.next();
                    hex_digits += 1;
                } else {
                    break;
                }
            }
            if hex_digits >= 2 {
                out.push_str("<H>");
            } else {
                out.push_str(&hex_buf);
            }
            continue;
        }

        if ch.is_ascii_digit() {
            consume_number_token(&mut chars);
            out.push_str("<N>");
            continue;
        }

        if (ch == '+' || ch == '-') && matches!(chars.peek(), Some(c) if c.is_ascii_digit()) {
            let prev_is_alnum = out
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
            if !prev_is_alnum {
                consume_number_token(&mut chars);
                out.push_str("<N>");
                continue;
            }
        }

        out.push(ch);
    }

    out
}

fn consume_number_token(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while let Some(&next) = chars.peek() {
        if next.is_ascii_digit() {
            let _ = chars.next();
        } else {
            break;
        }
    }

    if matches!(chars.peek(), Some('.')) {
        let mut clone = chars.clone();
        let _ = clone.next();
        if matches!(clone.peek(), Some(c) if c.is_ascii_digit()) {
            let _ = chars.next();
            while let Some(&next) = chars.peek() {
                if next.is_ascii_digit() {
                    let _ = chars.next();
                } else {
                    break;
                }
            }
        }
    }

    if matches!(chars.peek(), Some('e' | 'E')) {
        let mut clone = chars.clone();
        let _ = clone.next();
        if matches!(clone.peek(), Some('+' | '-')) {
            let _ = clone.next();
        }
        if matches!(clone.peek(), Some(c) if c.is_ascii_digit()) {
            let _ = chars.next();
            if matches!(chars.peek(), Some('+' | '-')) {
                let _ = chars.next();
            }
            while let Some(&next) = chars.peek() {
                if next.is_ascii_digit() {
                    let _ = chars.next();
                } else {
                    break;
                }
            }
        }
    }

    if matches!(chars.peek(), Some('%')) {
        let _ = chars.next();
    }
}

fn is_progress_bar_char(ch: char) -> bool {
    matches!(ch, '\u{2580}'..='\u{259F}' | '=' | '#' | '\u{2501}')
}
