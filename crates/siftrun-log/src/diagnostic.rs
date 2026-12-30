pub(crate) struct DiagnosticAnalysis {
    pub(crate) has_fatal_trace: bool,
    pub(crate) protected_lines: Vec<bool>,
}

pub(crate) fn analyze_diagnostics(
    lines: &[String],
    context_before: usize,
    context_after: usize,
) -> DiagnosticAnalysis {
    let n = lines.len();
    let mut fatal_lines = vec![false; n];
    let mut protected_lines = vec![false; n];
    let mut has_fatal_trace = false;
    let mut in_traceback = false;

    for (idx, line) in lines.iter().enumerate() {
        let starts_tb = is_traceback_header(line);
        let fatal = is_fatal_line(line);

        if starts_tb {
            in_traceback = true;
            has_fatal_trace = true;
            fatal_lines[idx] = true;
            protected_lines[idx] = true;
            continue;
        }

        if in_traceback {
            if is_stack_frame_or_continuation(line) {
                fatal_lines[idx] = true;
                protected_lines[idx] = true;
                continue;
            }
            if fatal {
                has_fatal_trace = true;
                fatal_lines[idx] = true;
                protected_lines[idx] = true;
                in_traceback = false;
                continue;
            }
            in_traceback = false;
        }

        if fatal {
            has_fatal_trace = true;
            fatal_lines[idx] = true;
            protected_lines[idx] = true;
        } else if is_diagnostic_preserve_line(line) {
            protected_lines[idx] = true;
        }
    }

    for (idx, &is_fatal) in fatal_lines.iter().enumerate() {
        if is_fatal {
            let start = idx.saturating_sub(context_before);
            let end = (idx + context_after).min(n.saturating_sub(1));
            for slot in &mut protected_lines[start..=end] {
                *slot = true;
            }
        }
    }

    for idx in 1..n {
        if protected_lines[idx] && looks_like_pipe_row(&lines[idx]) {
            let mut back = idx;
            while back > 0 {
                let prev = back - 1;
                if looks_like_table_separator(&lines[prev]) {
                    protected_lines[prev] = true;
                    if prev > 0 && looks_like_pipe_row(&lines[prev - 1]) {
                        protected_lines[prev - 1] = true;
                    }
                    break;
                }
                if !looks_like_pipe_row(&lines[prev]) {
                    break;
                }
                back = prev;
            }
        }
    }

    DiagnosticAnalysis {
        has_fatal_trace,
        protected_lines,
    }
}

pub(crate) fn is_traceback_header(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("Traceback (most recent call last):")
        || trimmed.starts_with("Traceback (")
        || trimmed.starts_with("stack backtrace:")
        || trimmed.starts_with("During handling of the above exception")
        || trimmed.starts_with("The above exception was the direct cause")
}

pub(crate) fn is_stack_frame_or_continuation(line: &str) -> bool {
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

pub(crate) fn is_fatal_line(line: &str) -> bool {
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
        "out of memory",
        "oom_kill",
        "oom killed",
        "oom-kill",
        "oom-killer",
        "oom killer",
        "cuda error:",
        "cublas_status_",
        "cudnn_status_",
        "nccl error",
        "nccl communicator",
        "nccl unhandled",
        "nccl internal error",
        "nccl system error",
        "nccl remote error",
        "nccl invalid usage",
        "nccl timeout",
        "nccl watchdog",
        "nccl aborted",
        "nccl failure",
        "processgroupnccl",
        "watchdog caught",
        "collective operation timeout",
        "slurmstepd: error",
        "srun: error",
        "due to time limit",
        "cancelled at",
        "exceeded job memory limit",
        "exceeded step memory limit",
        "killed by signal",
        "killed process",
        "terminated with signal",
        "exited with signal",
        "childfailederror",
        "torch.distributed.elastic.multiprocessing.errors",
        "panicked at",
        "segmentation fault",
        "bus error",
        "core dumped",
        "sigsegv",
        "sigabrt",
        "sigkill",
        "sigbus",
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
    if has_standalone_word(&lower, "panic")
        || is_slurmstepd_fatal(&lower)
        || is_torch_elastic_fatal(&lower)
        || has_shell_killed_message(&lower)
        || has_fatal_signal_number(&lower)
    {
        return true;
    }
    if has_error_or_exception_class(trimmed) {
        return true;
    }
    has_log_level_error_prefix(&lower)
}

fn is_slurmstepd_fatal(lower: &str) -> bool {
    if !lower.contains("slurmstepd") {
        return false;
    }
    let indicators = [
        "error", "killed", "oom", "cancel", "limit", "signal", "exceeded", "fail", "abort",
        "terminat",
    ];
    indicators.iter().any(|needle| lower.contains(needle))
}

fn is_torch_elastic_fatal(lower: &str) -> bool {
    if !lower.contains("torch.distributed.elastic") {
        return false;
    }
    let indicators = [
        "error",
        "failed",
        "failure",
        "exitcode",
        "killed",
        "signal",
        "abort",
        "timeout",
        "terminat",
        "exception",
    ];
    indicators.iter().any(|needle| lower.contains(needle))
}

fn has_shell_killed_message(lower: &str) -> bool {
    if lower == "killed" || lower.starts_with("killed ") || lower.starts_with("killed\t") {
        return true;
    }
    if lower.ends_with(": killed") || lower.ends_with(") killed") {
        return true;
    }
    if let Some(pos) = lower.find(" killed") {
        let after_idx = pos + " killed".len();
        let after_ok = after_idx == lower.len()
            || matches!(
                lower.as_bytes()[after_idx],
                b' ' | b'\t' | b'.' | b',' | b':' | b';' | b'(' | b')'
            );
        if after_ok {
            let prefix = lower[..pos].trim_end();
            if prefix.ends_with(|c: char| c.is_ascii_digit())
                && (prefix.contains("line ")
                    || prefix.contains("bash:")
                    || prefix.contains("sh:")
                    || prefix.contains("pid")
                    || prefix.contains("task"))
            {
                return true;
            }
        }
    }
    false
}

fn has_fatal_signal_number(lower: &str) -> bool {
    for sig in ["signal 6", "signal 7", "signal 9", "signal 11"] {
        if let Some(pos) = lower.find(sig) {
            let left_ok = pos == 0 || !is_word_byte(lower.as_bytes()[pos - 1]);
            let right_idx = pos + sig.len();
            let right_ok = right_idx == lower.len() || !is_word_byte(lower.as_bytes()[right_idx]);
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
}

pub(crate) fn is_diagnostic_preserve_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let diagnostic_substrings = [
        "nan detected",
        "inf detected",
        "loss is nan",
        "loss is inf",
        "gradient overflow",
        "exploding gradient",
        "diverged",
        "divergence detected",
        "out of memory",
    ];
    for needle in diagnostic_substrings {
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

fn looks_like_pipe_row(line: &str) -> bool {
    line.as_bytes().iter().filter(|&&b| b == b'|').count() >= 2
}

fn looks_like_table_separator(line: &str) -> bool {
    if !looks_like_pipe_row(line) {
        return false;
    }
    let trimmed = line.trim();
    let mut has_dash = false;
    for ch in trimmed.chars() {
        match ch {
            '-' | '=' => has_dash = true,
            '|' | ':' | '+' | ' ' | '\t' => {}
            _ => return false,
        }
    }
    has_dash
}
