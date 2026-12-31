pub(crate) struct DiagnosticAnalysis {
    pub(crate) has_fatal_trace: bool,
    pub(crate) protected_lines: Vec<bool>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LineDiagnosticKind {
    Normal,
    Preserve,
    Fatal,
}

pub(crate) fn analyze_diagnostics<S: AsRef<str>>(
    lines: &[S],
    context_before: usize,
    context_after: usize,
) -> DiagnosticAnalysis {
    let n = lines.len();
    let mut fatal_lines = vec![false; n];
    let mut protected_lines = vec![false; n];
    let mut has_fatal_trace = false;
    let mut in_traceback = false;
    let mut prev_non_tb: Option<(&str, LineDiagnosticKind)> = None;

    for (idx, raw_line) in lines.iter().enumerate() {
        let line = raw_line.as_ref();
        if !in_traceback
            && let Some((prev_line, prev_kind)) = prev_non_tb
            && line == prev_line
        {
            match prev_kind {
                LineDiagnosticKind::Fatal => {
                    has_fatal_trace = true;
                    fatal_lines[idx] = true;
                    protected_lines[idx] = true;
                }
                LineDiagnosticKind::Preserve => {
                    protected_lines[idx] = true;
                }
                LineDiagnosticKind::Normal => {}
            }
            continue;
        }

        if is_traceback_header(line) {
            in_traceback = true;
            has_fatal_trace = true;
            fatal_lines[idx] = true;
            protected_lines[idx] = true;
            prev_non_tb = None;
            continue;
        }

        if in_traceback {
            if is_stack_frame_or_continuation(line) {
                fatal_lines[idx] = true;
                protected_lines[idx] = true;
                prev_non_tb = None;
                continue;
            }
            let kind = classify_non_traceback_line(line);
            prev_non_tb = Some((line, kind));
            if kind == LineDiagnosticKind::Fatal {
                has_fatal_trace = true;
                fatal_lines[idx] = true;
                protected_lines[idx] = true;
                in_traceback = false;
                continue;
            }
            in_traceback = false;
            if kind == LineDiagnosticKind::Preserve {
                protected_lines[idx] = true;
            }
            continue;
        }

        let kind = classify_non_traceback_line(line);
        prev_non_tb = Some((line, kind));
        match kind {
            LineDiagnosticKind::Fatal => {
                has_fatal_trace = true;
                fatal_lines[idx] = true;
                protected_lines[idx] = true;
            }
            LineDiagnosticKind::Preserve => {
                protected_lines[idx] = true;
            }
            LineDiagnosticKind::Normal => {}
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
        if protected_lines[idx] && looks_like_pipe_row(lines[idx].as_ref()) {
            let mut back = idx;
            while back > 0 {
                let prev = back - 1;
                if looks_like_table_separator(lines[prev].as_ref()) {
                    protected_lines[prev] = true;
                    if prev > 0 && looks_like_pipe_row(lines[prev - 1].as_ref()) {
                        protected_lines[prev - 1] = true;
                    }
                    break;
                }
                if !looks_like_pipe_row(lines[prev].as_ref()) {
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
    let first = match trimmed.as_bytes().first() {
        Some(&b) => b,
        None => return false,
    };
    match first {
        b'T' => {
            trimmed.starts_with("Traceback (")
                || trimmed.starts_with("The above exception was the direct cause")
        }
        b's' => trimmed.starts_with("stack backtrace:"),
        b'D' => trimmed.starts_with("During handling of the above exception"),
        _ => false,
    }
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
    if trimmed.bytes().all(|b| matches!(b, b'~' | b'^' | b' ')) {
        return true;
    }
    let bytes = trimmed.as_bytes();
    let mut digits = 0;
    while digits < bytes.len() && bytes[digits].is_ascii_digit() {
        digits += 1;
    }
    digits > 0 && digits < bytes.len() && bytes[digits] == b':'
}

fn classify_non_traceback_line(line: &str) -> LineDiagnosticKind {
    let trimmed = line.trim();
    let bytes = trimmed.as_bytes();
    let n = bytes.len();
    if n < 3 {
        return LineDiagnosticKind::Normal;
    }

    if trimmed.starts_with("FAILED ") {
        return LineDiagnosticKind::Fatal;
    }

    let mut preserve = false;
    let mut i = 0;
    let limit = n - 1;

    while i < limit {
        let b0 = bytes[i];
        if b0 < b'A' {
            i += 1;
            continue;
        }
        let rest = &bytes[i..];
        let b1 = bytes[i + 1];

        if b0 == b'[' {
            let b1_lo = b1 | 0x20;
            if (b1_lo == b'f' && starts_with_ascii_ci(rest, b"[fatal]"))
                || (b1_lo == b'c' && starts_with_ascii_ci(rest, b"[critical]"))
                || (b1_lo == b'p' && starts_with_ascii_ci(rest, b"[panic]"))
                || (b1_lo == b'e'
                    && starts_with_ascii_ci(rest, b"[error]")
                    && (i == 0 || (bytes[i - 1] == b' ' && i + 7 < n && bytes[i + 7] == b' ')))
            {
                return LineDiagnosticKind::Fatal;
            }
            i += 1;
            continue;
        }

        if b0 == b'E' {
            if b1 == b'r' && matches_error_class_at(bytes, i, b"Error") {
                return LineDiagnosticKind::Fatal;
            }
            if b1 == b'x' && matches_error_class_at(bytes, i, b"Exception") {
                return LineDiagnosticKind::Fatal;
            }
        }

        match (b0 | 0x20, b1 | 0x20) {
            (b'b', b'u') => {
                if starts_with_ascii_ci(rest, b"bus error") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'c', b'u') => {
                if starts_with_ascii_ci(rest, b"cuda out of memory")
                    || starts_with_ascii_ci(rest, b"cuda error:")
                    || starts_with_ascii_ci(rest, b"cublas_status_")
                    || starts_with_ascii_ci(rest, b"cudnn_status_")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'c', b'o') => {
                if starts_with_ascii_ci(rest, b"collective operation timeout")
                    || starts_with_ascii_ci(rest, b"core dumped")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'c', b'a') => {
                if starts_with_ascii_ci(rest, b"cancelled at")
                    || starts_with_ascii_ci(rest, b"caused by:")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'c', b'h') => {
                if starts_with_ascii_ci(rest, b"childfailederror") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'c', b'r') => {
                if starts_with_ascii_ci(rest, b"critical:") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'd', b'u') => {
                if starts_with_ascii_ci(rest, b"due to time limit") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'd', b'i') => {
                if !preserve
                    && (starts_with_ascii_ci(rest, b"diverged")
                        || starts_with_ascii_ci(rest, b"divergence detected"))
                {
                    preserve = true;
                }
            }
            (b'e', b'x') => {
                if starts_with_ascii_ci(rest, b"exceeded job memory limit")
                    || starts_with_ascii_ci(rest, b"exceeded step memory limit")
                    || starts_with_ascii_ci(rest, b"exited with signal")
                {
                    return LineDiagnosticKind::Fatal;
                }
                if !preserve && starts_with_ascii_ci(rest, b"exploding gradient") {
                    preserve = true;
                }
            }
            (b'e', b'r') => {
                if starts_with_ascii_ci(rest, b"error:")
                    && (i == 0
                        || (bytes[i - 1] == b' ' && i + 6 < n && bytes[i + 6] == b' ')
                        || matches_compiler_location_before(bytes, i))
                {
                    return LineDiagnosticKind::Fatal;
                }
                if starts_with_ascii_ci(rest, b"error[")
                    && matches_rustc_error_code_at(bytes, i)
                    && (i == 0
                        || bytes[i - 1] == b' '
                        || matches_compiler_location_before(bytes, i))
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'f', b'a') => {
                if starts_with_ascii_ci(rest, b"fatal error")
                    || starts_with_ascii_ci(rest, b"fatal:")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'g', b'r') => {
                if !preserve && starts_with_ascii_ci(rest, b"gradient overflow") {
                    preserve = true;
                }
            }
            (b'i', b'n') => {
                if !preserve
                    && (starts_with_ascii_ci(rest, b"inf detected")
                        || matches_standalone_word_at(bytes, i, b"inf")
                        || matches_standalone_word_at(bytes, i, b"infinity"))
                {
                    preserve = true;
                }
            }
            (b'k', b'i') => {
                if starts_with_ascii_ci(rest, b"killed")
                    && (starts_with_ascii_ci(rest, b"killed by signal")
                        || starts_with_ascii_ci(rest, b"killed process")
                        || matches_shell_killed_at(bytes, i))
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'l', b'o') => {
                if !preserve
                    && (starts_with_ascii_ci(rest, b"loss is nan")
                        || starts_with_ascii_ci(rest, b"loss is inf"))
                {
                    preserve = true;
                }
            }
            (b'n', b'c') => {
                if starts_with_ascii_ci(rest, b"nccl ")
                    && matches_nccl_fatal_after_prefix(&rest[5..])
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'n', b'i') => {
                if starts_with_ascii_ci(rest, b"ninja: build stopped") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'n', b'a') => {
                if !preserve
                    && (starts_with_ascii_ci(rest, b"nan detected")
                        || matches_standalone_word_at(bytes, i, b"nan"))
                {
                    preserve = true;
                }
            }
            (b'o', b'u') => {
                if starts_with_ascii_ci(rest, b"outofmemoryerror")
                    || starts_with_ascii_ci(rest, b"out of memory")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'o', b'o') => {
                if starts_with_ascii_ci(rest, b"oom_kill")
                    || starts_with_ascii_ci(rest, b"oom killed")
                    || starts_with_ascii_ci(rest, b"oom-kill")
                    || starts_with_ascii_ci(rest, b"oom killer")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'p', b'r') => {
                if starts_with_ascii_ci(rest, b"processgroupnccl") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'p', b'a') => {
                if starts_with_ascii_ci(rest, b"panicked at")
                    || starts_with_ascii_ci(rest, b"panic:")
                    || matches_standalone_word_at(bytes, i, b"panic")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b's', b'l') => {
                if starts_with_ascii_ci(rest, b"slurmstepd") && has_slurmstepd_indicator(bytes) {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b's', b'r') => {
                if starts_with_ascii_ci(rest, b"srun: error") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b's', b'e') => {
                if starts_with_ascii_ci(rest, b"segmentation fault") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b's', b'i') => {
                if starts_with_ascii_ci(rest, b"sigsegv")
                    || starts_with_ascii_ci(rest, b"sigabrt")
                    || starts_with_ascii_ci(rest, b"sigkill")
                    || starts_with_ascii_ci(rest, b"sigbus")
                    || matches_fatal_signal_number_at(bytes, i)
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b's', b't') => {
                if starts_with_ascii_ci(rest, b"stack overflow") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b't', b'e') => {
                if starts_with_ascii_ci(rest, b"terminated with signal") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b't', b'o') => {
                if starts_with_ascii_ci(rest, b"torch.distributed.elastic")
                    && (starts_with_ascii_ci(
                        rest,
                        b"torch.distributed.elastic.multiprocessing.errors",
                    ) || has_torch_elastic_indicator(bytes))
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'u', b'n') => {
                if starts_with_ascii_ci(rest, b"uncaught exception")
                    || starts_with_ascii_ci(rest, b"unhandled exception")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'w', b'a') if starts_with_ascii_ci(rest, b"watchdog caught") => {
                return LineDiagnosticKind::Fatal;
            }
            _ => {}
        }

        i += 1;
    }

    if preserve {
        LineDiagnosticKind::Preserve
    } else {
        LineDiagnosticKind::Normal
    }
}

fn matches_compiler_location_before(bytes: &[u8], error_idx: usize) -> bool {
    let mut pos = error_idx;
    while pos > 0 && matches!(bytes[pos - 1], b' ' | b'\t') {
        pos -= 1;
    }
    if pos == 0 || bytes[pos - 1] != b':' {
        return false;
    }
    let before_colon = pos - 1;
    if before_colon == 0 {
        return false;
    }

    if bytes[before_colon - 1] == b')' {
        let mut j = before_colon - 1;
        let digits_end = j;
        while j > 0 && bytes[j - 1].is_ascii_digit() {
            j -= 1;
        }
        if j == digits_end || j == 0 {
            return false;
        }
        if bytes[j - 1] == b',' {
            j -= 1;
            while j > 0 && matches!(bytes[j - 1], b' ' | b'\t') {
                j -= 1;
            }
            let line_digits_end = j;
            while j > 0 && bytes[j - 1].is_ascii_digit() {
                j -= 1;
            }
            if j == line_digits_end || j == 0 {
                return false;
            }
        }
        if bytes[j - 1] != b'(' {
            return false;
        }
        return has_path_token_before(bytes, j - 1);
    }

    let mut j = before_colon;
    let first_digits_end = j;
    while j > 0 && bytes[j - 1].is_ascii_digit() {
        j -= 1;
    }
    if j == first_digits_end || j == 0 || bytes[j - 1] != b':' {
        return false;
    }
    let colon1 = j - 1;
    if colon1 == 0 {
        return false;
    }

    if bytes[colon1 - 1].is_ascii_digit() {
        let mut k = colon1;
        while k > 0 && bytes[k - 1].is_ascii_digit() {
            k -= 1;
        }
        if k > 0 && bytes[k - 1] == b':' && has_path_token_before(bytes, k - 1) {
            return true;
        }
    }

    has_path_token_before(bytes, colon1)
}

fn has_path_token_before(bytes: &[u8], end: usize) -> bool {
    if end == 0 {
        return false;
    }
    let last = bytes[end - 1];
    if last.is_ascii_whitespace() || matches!(last, b':' | b'(' | b'[' | b'{' | b',') {
        return false;
    }
    let mut start = end;
    let mut has_alpha = false;
    while start > 0 {
        let b = bytes[start - 1];
        if b.is_ascii_whitespace() {
            break;
        }
        if b.is_ascii_alphabetic() {
            has_alpha = true;
        }
        start -= 1;
    }
    has_alpha
}

fn matches_rustc_error_code_at(bytes: &[u8], idx: usize) -> bool {
    let start = idx + 6;
    if start >= bytes.len() {
        return false;
    }
    let mut j = start;
    let max_end = (start + 12).min(bytes.len());
    while j < max_end && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-')) {
        j += 1;
    }
    j > start && j + 1 < bytes.len() && bytes[j] == b']' && bytes[j + 1] == b':'
}

fn matches_nccl_fatal_after_prefix(after_space: &[u8]) -> bool {
    starts_with_ascii_ci(after_space, b"error")
        || starts_with_ascii_ci(after_space, b"communicator")
        || starts_with_ascii_ci(after_space, b"unhandled")
        || starts_with_ascii_ci(after_space, b"internal error")
        || starts_with_ascii_ci(after_space, b"system error")
        || starts_with_ascii_ci(after_space, b"remote error")
        || starts_with_ascii_ci(after_space, b"invalid usage")
        || starts_with_ascii_ci(after_space, b"timeout")
        || starts_with_ascii_ci(after_space, b"watchdog")
        || starts_with_ascii_ci(after_space, b"aborted")
        || starts_with_ascii_ci(after_space, b"failure")
}

fn has_slurmstepd_indicator(bytes: &[u8]) -> bool {
    let indicators: [&[u8]; 10] = [
        b"error",
        b"killed",
        b"oom",
        b"cancel",
        b"limit",
        b"signal",
        b"exceeded",
        b"fail",
        b"abort",
        b"terminat",
    ];
    indicators
        .iter()
        .any(|needle| contains_ascii_ci(bytes, needle))
}

fn has_torch_elastic_indicator(bytes: &[u8]) -> bool {
    let indicators: [&[u8]; 10] = [
        b"error",
        b"failed",
        b"failure",
        b"exitcode",
        b"killed",
        b"signal",
        b"abort",
        b"timeout",
        b"terminat",
        b"exception",
    ];
    indicators
        .iter()
        .any(|needle| contains_ascii_ci(bytes, needle))
}

fn matches_shell_killed_at(bytes: &[u8], idx: usize) -> bool {
    let n = bytes.len();
    let after_idx = idx + 6;
    if idx == 0 && (after_idx == n || matches!(bytes[after_idx], b' ' | b'\t')) {
        return true;
    }
    if after_idx == n && idx >= 2 && bytes[idx - 1] == b' ' && matches!(bytes[idx - 2], b':' | b')')
    {
        return true;
    }
    if idx > 0 && bytes[idx - 1] == b' ' {
        let after_ok = after_idx == n
            || matches!(
                bytes[after_idx],
                b' ' | b'\t' | b'.' | b',' | b':' | b';' | b'(' | b')'
            );
        if after_ok {
            let mut prefix_end = idx - 1;
            while prefix_end > 0 && bytes[prefix_end - 1].is_ascii_whitespace() {
                prefix_end -= 1;
            }
            let prefix = &bytes[..prefix_end];
            if prefix.last().is_some_and(u8::is_ascii_digit)
                && (contains_ascii_ci(prefix, b"line ")
                    || contains_ascii_ci(prefix, b"bash:")
                    || contains_ascii_ci(prefix, b"sh:")
                    || contains_ascii_ci(prefix, b"pid")
                    || contains_ascii_ci(prefix, b"task"))
            {
                return true;
            }
        }
    }
    false
}

fn matches_fatal_signal_number_at(bytes: &[u8], idx: usize) -> bool {
    if !starts_with_ascii_ci(&bytes[idx..], b"signal ") {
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
        b'6' | b'7' | b'9' => 1,
        b'1' if after_prefix + 1 < bytes.len() && bytes[after_prefix + 1] == b'1' => 2,
        _ => return false,
    };
    let right_idx = after_prefix + sig_len;
    right_idx == bytes.len() || !is_word_byte(bytes[right_idx])
}

fn matches_error_class_at(bytes: &[u8], idx: usize, suffix: &[u8]) -> bool {
    let end = idx + suffix.len();
    if end > bytes.len() || &bytes[idx..end] != suffix {
        return false;
    }
    if end < bytes.len() && !matches!(bytes[end], b':' | b'(') {
        return false;
    }
    let mut token_start = idx;
    let mut last_dot: Option<usize> = None;
    while token_start > 0 {
        let prev = bytes[token_start - 1];
        if prev.is_ascii_alphanumeric() || prev == b'_' {
            token_start -= 1;
        } else if prev == b'.' {
            if last_dot.is_none() {
                last_dot = Some(token_start - 1);
            }
            token_start -= 1;
        } else {
            break;
        }
    }
    if !bytes[token_start].is_ascii_alphabetic() && bytes[token_start] != b'_' {
        return false;
    }
    let seg_start = match last_dot {
        Some(dot_idx) => dot_idx + 1,
        None => token_start,
    };
    end - seg_start > 5
}

fn matches_standalone_word_at(bytes: &[u8], idx: usize, word_lower: &[u8]) -> bool {
    let end = idx + word_lower.len();
    if end > bytes.len() {
        return false;
    }
    if idx > 0 && is_word_byte(bytes[idx - 1]) {
        return false;
    }
    if end < bytes.len() && is_word_byte(bytes[end]) {
        return false;
    }
    bytes[idx..end].eq_ignore_ascii_case(word_lower)
}

#[inline]
pub(crate) fn starts_with_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    haystack.len() >= needle_lower.len()
        && haystack[..needle_lower.len()].eq_ignore_ascii_case(needle_lower)
}

pub(crate) fn find_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> Option<usize> {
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

#[inline]
pub(crate) fn contains_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    find_ascii_ci(haystack, needle_lower).is_some()
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn looks_like_pipe_row(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut ascii_pipes = 0u8;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'|' => {
                ascii_pipes += 1;
                if ascii_pipes >= 2 {
                    return true;
                }
            }
            0xE2 if i + 2 < bytes.len() => {
                let b1 = bytes[i + 1];
                let b2 = bytes[i + 2];
                if (b1 == 0x94 && matches!(b2, 0x82 | 0x83)) || (b1 == 0x95 && b2 == 0x91) {
                    return true;
                }
                i += 3;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

fn looks_like_table_separator(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    if looks_like_ascii_table_separator(trimmed) {
        return true;
    }
    looks_like_unicode_table_separator(trimmed)
}

fn looks_like_ascii_table_separator(trimmed: &str) -> bool {
    let mut has_dash = false;
    let mut pipe_count = 0u8;
    let mut plus_count = 0u8;
    for &b in trimmed.as_bytes() {
        match b {
            b'-' | b'=' => has_dash = true,
            b'|' => pipe_count = pipe_count.saturating_add(1),
            b'+' => plus_count = plus_count.saturating_add(1),
            b':' | b' ' | b'\t' => {}
            _ => return false,
        }
    }
    has_dash && (pipe_count >= 2 || plus_count >= 2)
}

fn looks_like_unicode_table_separator(trimmed: &str) -> bool {
    let mut has_horizontal = false;
    let mut has_bottom_corner = false;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if !('\u{2500}'..='\u{257F}').contains(&ch) {
            return false;
        }
        match ch {
            '─' | '━' | '═' | '┄' | '┅' | '┈' | '┉' | '╌' | '╍' => {
                has_horizontal = true
            }
            '└' | '┕' | '┖' | '┗' | '┘' | '┙' | '┚' | '┛' | '╘' | '╙' | '╚' | '╛' | '╜' | '╝'
            | '╰' | '╯' | '┴' | '┻' | '╩' | '╧' | '╨' => has_bottom_corner = true,
            _ => {}
        }
    }
    has_horizontal && !has_bottom_corner
}
