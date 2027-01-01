const MAX_FATAL_CONTINUATION_LINES: usize = 12;
const MAX_TEX_CONTINUATION_LINES: usize = 4;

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum FatalContinuation {
    None,
    RustcSpan {
        remaining: usize,
    },
    ExceptionDetail {
        remaining: usize,
        is_validation: bool,
    },
    TexError {
        remaining: usize,
    },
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
    let mut bare_tb_until: Option<usize> = None;
    let mut continuation = FatalContinuation::None;
    let mut prev_non_tb: Option<(&str, LineDiagnosticKind)> = None;

    for (idx, raw_line) in lines.iter().enumerate() {
        let line = raw_line.as_ref();
        if !in_traceback
            && continuation == FatalContinuation::None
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
            bare_tb_until = None;
            continuation = FatalContinuation::None;
            has_fatal_trace = true;
            fatal_lines[idx] = true;
            protected_lines[idx] = true;
            prev_non_tb = None;
            continue;
        }

        if in_traceback {
            if let Some(end_idx) = bare_tb_until {
                fatal_lines[idx] = true;
                protected_lines[idx] = true;
                prev_non_tb = None;
                if idx >= end_idx {
                    has_fatal_trace = true;
                    in_traceback = false;
                    bare_tb_until = None;
                    continuation = fatal_continuation_for_line(line);
                }
                continue;
            }
            if is_stack_frame_or_continuation(line) {
                fatal_lines[idx] = true;
                protected_lines[idx] = true;
                prev_non_tb = None;
                continue;
            }
            let kind = classify_non_traceback_line(line);
            if kind == LineDiagnosticKind::Fatal {
                has_fatal_trace = true;
                fatal_lines[idx] = true;
                protected_lines[idx] = true;
                in_traceback = false;
                continuation = fatal_continuation_for_line(line);
                prev_non_tb = (continuation == FatalContinuation::None).then_some((line, kind));
                continue;
            }
            prev_non_tb = Some((line, kind));
            in_traceback = false;
            if kind == LineDiagnosticKind::Preserve {
                protected_lines[idx] = true;
            }
            continue;
        }

        if continuation != FatalContinuation::None {
            let next_line = lines.get(idx + 1).map(AsRef::as_ref);
            if let Some(next_cont) = advance_fatal_continuation(continuation, line, next_line) {
                has_fatal_trace = true;
                fatal_lines[idx] = true;
                protected_lines[idx] = true;
                continuation = next_cont;
                prev_non_tb = None;
                continue;
            }
            continuation = FatalContinuation::None;
        }

        let is_file_header = is_python_file_line_header(line);
        if is_file_header && let Some(end_idx) = find_bare_syntax_error_end(lines, idx) {
            in_traceback = true;
            bare_tb_until = Some(end_idx);
            has_fatal_trace = true;
            fatal_lines[idx] = true;
            protected_lines[idx] = true;
            prev_non_tb = None;
            continue;
        }

        let kind = classify_non_traceback_line(line);
        match kind {
            LineDiagnosticKind::Fatal => {
                has_fatal_trace = true;
                fatal_lines[idx] = true;
                protected_lines[idx] = true;
                continuation = fatal_continuation_for_line(line);
                prev_non_tb = (!is_file_header && continuation == FatalContinuation::None)
                    .then_some((line, kind));
            }
            LineDiagnosticKind::Preserve => {
                protected_lines[idx] = true;
                prev_non_tb = (!is_file_header).then_some((line, kind));
            }
            LineDiagnosticKind::Normal => {
                prev_non_tb = (!is_file_header).then_some((line, kind));
            }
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
    let body = strip_optional_rank_prefix(line);
    if is_pytest_assertion_diff_body(body) {
        return LineDiagnosticKind::Fatal;
    }

    let trimmed = if line.starts_with([' ', '\t']) {
        strip_optional_rank_prefix(body.trim()).trim()
    } else {
        body.trim()
    };
    let bytes = trimmed.as_bytes();
    let n = bytes.len();
    if n < 3 {
        return LineDiagnosticKind::Normal;
    }

    if trimmed.starts_with("FAILED ")
        || trimmed.starts_with("ERROR collecting ")
        || (trimmed.starts_with("test ") && trimmed.ends_with(" ... FAILED"))
        || trimmed.starts_with("test result: FAILED.")
        || trimmed.starts_with("--- FAIL: ")
        || (trimmed.starts_with("Error in ") && trimmed.contains(':'))
        || trimmed == "Execution halted"
        || trimmed == "SystemExit"
        || trimmed.starts_with("SystemExit:")
        || trimmed == "KeyboardInterrupt"
        || trimmed.starts_with("KeyboardInterrupt:")
        || trimmed.starts_with("I couldn't open database file ")
        || trimmed.starts_with("I couldn't open file name ")
        || trimmed.starts_with("Latexmk: Errors,")
        || is_apt_error_prefix(trimmed)
        || is_npm_error_prefix(trimmed)
        || is_latex_fatal_header(trimmed)
        || starts_with_ascii_ci(bytes, b"error:")
        || (starts_with_ascii_ci(bytes, b"error[") && contains_ascii_ci(bytes, b"]:"))
        || starts_with_ascii_ci(bytes, b"could not override ")
        || starts_with_ascii_ci(bytes, b"cmake error")
        || is_gnu_make_fatal(bytes)
        || is_curl_error_bytes(bytes)
        || ((starts_with_ascii_ci(bytes, b"in '") || starts_with_ascii_ci(bytes, b"in \""))
            && (contains_ascii_ci(bytes, b"could not find ")
                || contains_ascii_ci(bytes, b"could not load ")))
    {
        return LineDiagnosticKind::Fatal;
    }

    let mut preserve = starts_with_ascii_ci(bytes, b"-- could not find ");
    let mut checked_assertion_failed = false;
    let mut checked_torchrun_exitcode = false;
    let mut checked_torch_cpp_info: Option<bool> = None;
    let mut has_glibc_version = false;
    let mut has_not_found = false;
    let mut has_shell_prefix = false;
    let mut i = 0;
    let limit = n - 1;

    while i < limit {
        let b0 = bytes[i];
        if b0 == b'4' {
            if starts_with_ascii_ci(&bytes[i..], b"429 too many requests") {
                return LineDiagnosticKind::Fatal;
            }
            i += 1;
            continue;
        }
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
                    && ((starts_with_ascii_ci(rest, b"[error]")
                        && (i == 0
                            || (bytes[i - 1] == b' ' && i + 7 < n && bytes[i + 7] == b' ')))
                        || starts_with_ascii_ci(rest, b"[e:onnxruntime:")))
                || (b1_lo == b's' && matches_siftrun_fatal_tag(rest))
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
            (b'a', b'b') => {
                if starts_with_ascii_ci(rest, b"aborted")
                    && matches_shell_aborted_at(bytes, i, has_shell_prefix)
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'a', b'd') => {
                if starts_with_ascii_ci(rest, b"addresssanitizer:")
                    || starts_with_ascii_ci(rest, b"address already in use")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'a', b'n') => {
                if starts_with_ascii_ci(rest, b"an illegal memory access was encountered") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'a', b's') => {
                if !checked_assertion_failed
                    && starts_with_ascii_ci(rest, b"assertion ")
                    && (i == 0 || !is_word_byte(bytes[i - 1]))
                {
                    if has_failed_after_assertion(&rest[9..]) {
                        return LineDiagnosticKind::Fatal;
                    }
                    checked_assertion_failed = true;
                }
            }
            (b'b', b'a') => {
                if !has_shell_prefix
                    && (i == 0 || !is_word_byte(bytes[i - 1]))
                    && starts_with_ascii_ci(rest, b"bash:")
                {
                    has_shell_prefix = true;
                }
                if matches_backend_compiler_failed_at(bytes, i) {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'b', b'u') => {
                if starts_with_ascii_ci(rest, b"bus error") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'c', b'u') => {
                if starts_with_ascii_ci(rest, b"cuda out of memory")
                    || starts_with_ascii_ci(rest, b"cuda error:")
                    || starts_with_ascii_ci(rest, b"cuda driver version is insufficient")
                    || starts_with_ascii_ci(rest, b"cublas_status_")
                    || starts_with_ascii_ci(rest, b"cudnn_status_")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'c', b'o') => {
                if starts_with_ascii_ci(rest, b"collective operation timeout")
                    || starts_with_ascii_ci(rest, b"connection reset by peer")
                    || starts_with_ascii_ci(rest, b"core dumped")
                    || starts_with_ascii_ci(rest, b"corrupt archive")
                    || starts_with_ascii_ci(rest, b"corrupted size vs. prev_size")
                    || (starts_with_ascii_ci(rest, b"command not found")
                        && i >= 2
                        && bytes[i - 2] == b':'
                        && bytes[i - 1] == b' ')
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'c', b'a') => {
                if starts_with_ascii_ci(rest, b"cancelled at")
                    || starts_with_ascii_ci(rest, b"caused by:")
                    || starts_with_ascii_ci(rest, b"cannot find -l")
                    || starts_with_ascii_ci(rest, b"cannot find zipfile directory")
                    || starts_with_ascii_ci(rest, b"cannot allocate memory")
                    || starts_with_ascii_ci(rest, b"cannot access gated repo")
                    || (starts_with_ascii_ci(rest, b"can't open file '")
                        && i >= 2
                        && bytes[i - 2] == b':'
                        && bytes[i - 1] == b' ')
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'c', b'h') => {
                if starts_with_ascii_ci(rest, b"childfailederror")
                    || starts_with_ascii_ci(rest, b"check failed:")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'c', b'r') => {
                if starts_with_ascii_ci(rest, b"critical:") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'd', b'a') => {
                if starts_with_ascii_ci(rest, b"data_loss:") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'd', b'e') => {
                if starts_with_ascii_ci(rest, b"device-side assert triggered") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'd', b'o') => {
                if starts_with_ascii_ci(rest, b"double free or corruption") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'd', b'u') => {
                if starts_with_ascii_ci(rest, b"due to time limit")
                    || starts_with_ascii_ci(rest, b"due to preemption")
                    || starts_with_ascii_ci(rest, b"due to node failure")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'd', b'i') => {
                if starts_with_ascii_ci(rest, b"disk quota exceeded") {
                    return LineDiagnosticKind::Fatal;
                }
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
                    || starts_with_ascii_ci(rest, b"exited on signal")
                {
                    return LineDiagnosticKind::Fatal;
                }
                if !preserve && starts_with_ascii_ci(rest, b"exploding gradient") {
                    preserve = true;
                }
            }
            (b'e', b'r') => {
                if starts_with_ascii_ci(rest, b"error is not recoverable")
                    || starts_with_ascii_ci(rest, b"error response from daemon:")
                {
                    return LineDiagnosticKind::Fatal;
                }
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
                    || matches_fatal_colon_at(bytes, i)
                    || starts_with_ascii_ci(rest, b"failed_precondition:")
                    || starts_with_ascii_ci(rest, b"failed to initialize nvml:")
                {
                    return LineDiagnosticKind::Fatal;
                }
                if !checked_torchrun_exitcode && starts_with_ascii_ci(rest, b"failed (exitcode:") {
                    if contains_ascii_ci(bytes, b"local_rank:")
                        || contains_ascii_ci(bytes, b"torch/distributed/elastic/")
                    {
                        return LineDiagnosticKind::Fatal;
                    }
                    checked_torchrun_exitcode = true;
                }
            }
            (b'f', b'l') => {
                if matches_standalone_word_at(bytes, i, b"floating point exception") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'f', b'o') => {
                if starts_with_ascii_ci(rest, b"found no nvidia driver on your system") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'f', b'r') => {
                if starts_with_ascii_ci(rest, b"free(): invalid ") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'g', b'l') => {
                if !has_glibc_version && starts_with_ascii_ci(rest, b"glibcxx_") {
                    if has_not_found {
                        return LineDiagnosticKind::Fatal;
                    }
                    has_glibc_version = true;
                }
            }
            (b'g', b'r') => {
                if !preserve && starts_with_ascii_ci(rest, b"gradient overflow") {
                    preserve = true;
                }
            }
            (b'h', b'y') => {
                if starts_with_ascii_ci(rest, b"hydra_full_error=1") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'i', b'l') => {
                if starts_with_ascii_ci(rest, b"illegal instruction") {
                    return LineDiagnosticKind::Fatal;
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
            (b'i', b's') => {
                if (starts_with_ascii_ci(rest, b"is not in struct")
                    && has_struct_key_guard(&bytes[..i]))
                    || starts_with_ascii_ci(
                        rest,
                        b"is not recognized as an internal or external command",
                    )
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'k', b'i') => {
                if starts_with_ascii_ci(rest, b"killed")
                    && (starts_with_ascii_ci(rest, b"killed by signal")
                        || matches_standalone_word_at(bytes, i, b"killed process")
                        || matches_shell_killed_at(bytes, i, has_shell_prefix))
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'l', b'd') => {
                if starts_with_ascii_ci(rest, b"ld returned 1 exit status") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'l', b'e') => {
                if starts_with_ascii_ci(rest, b"leaksanitizer:") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'l', b'i') => {
                if !has_shell_prefix
                    && (i == 0 || !is_word_byte(bytes[i - 1]))
                    && starts_with_ascii_ci(rest, b"line ")
                {
                    has_shell_prefix = true;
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
            (b'm', b'a') => {
                if starts_with_ascii_ci(rest, b"malloc(): ") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'm', b'e') => {
                if starts_with_ascii_ci(rest, b"memorysanitizer:") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'm', b'u') => {
                if starts_with_ascii_ci(rest, b"multiple definition of ")
                    || starts_with_ascii_ci(rest, b"munmap_chunk(): ")
                {
                    return LineDiagnosticKind::Fatal;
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
            (b'n', b'o') => {
                if starts_with_ascii_ci(rest, b"no module named ")
                    || starts_with_ascii_ci(rest, b"no space left on device")
                    || starts_with_ascii_ci(rest, b"no solution found when resolving dependencies")
                    || starts_with_ascii_ci(rest, b"no matching distribution found for ")
                    || (starts_with_ascii_ci(rest, b"no such file or directory")
                        && i >= 2
                        && matches!(bytes[i - 2], b':' | b']')
                        && bytes[i - 1] == b' ')
                {
                    return LineDiagnosticKind::Fatal;
                }
                if !has_not_found && starts_with_ascii_ci(rest, b"not found") {
                    if has_glibc_version {
                        return LineDiagnosticKind::Fatal;
                    }
                    has_not_found = true;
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
            (b'o', b'c') => {
                if starts_with_ascii_ci(rest, b"oci runtime create failed:") {
                    return LineDiagnosticKind::Fatal;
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
            (b'p', b'e') => {
                if starts_with_ascii_ci(rest, b"permission denied")
                    && (starts_with_ascii_ci(rest, b"permission denied (publickey)")
                        || starts_with_ascii_ci(rest, b"permission denied (publickey,")
                        || (i >= 2
                            && bytes[i - 2] == b':'
                            && bytes[i - 1] == b' '
                            && (i + 17 == n || !is_word_byte(bytes[i + 17]))))
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'p', b'i') => {
                if !has_shell_prefix
                    && (i == 0 || !is_word_byte(bytes[i - 1]))
                    && starts_with_ascii_ci(rest, b"pid")
                    && rest
                        .get(3)
                        .is_some_and(|&b| matches!(b, b' ' | b':' | b'=' | b'[' | b'('))
                {
                    has_shell_prefix = true;
                }
            }
            (b'p', b'r') => {
                if starts_with_ascii_ci(rest, b"processgroupnccl") {
                    let is_benign_info = *checked_torch_cpp_info
                        .get_or_insert_with(|| is_benign_torch_cpp_info_line(trimmed));
                    if !is_benign_info {
                        return LineDiagnosticKind::Fatal;
                    }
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
            (b'p', b'u') => {
                if starts_with_ascii_ci(rest, b"pure virtual method called") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'r', b'e') => {
                if starts_with_ascii_ci(rest, b"resource_exhausted:")
                    || starts_with_ascii_ci(rest, b"read-only file system")
                    || matches_resolve_package_not_found_at(bytes, i)
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b's', b'h') => {
                if !has_shell_prefix
                    && (i == 0 || !is_word_byte(bytes[i - 1]))
                    && starts_with_ascii_ci(rest, b"sh:")
                {
                    has_shell_prefix = true;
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
                    || matches_standalone_word_at(bytes, i, b"sigfpe")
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
            (b't', b'a') => {
                if !has_shell_prefix
                    && (i == 0 || !is_word_byte(bytes[i - 1]))
                    && (starts_with_ascii_ci(rest, b"task ")
                        || starts_with_ascii_ci(rest, b"task:"))
                {
                    has_shell_prefix = true;
                }
            }
            (b't', b'e') => {
                if starts_with_ascii_ci(rest, b"terminated with signal")
                    || starts_with_ascii_ci(rest, b"terminate called after throwing")
                    || starts_with_ascii_ci(rest, b"terminate called without an active exception")
                    || starts_with_ascii_ci(rest, b"temporary failure in name resolution")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b't', b'h') => {
                if starts_with_ascii_ci(rest, b"threadsanitizer:") {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b't', b'o') => {
                if starts_with_ascii_ci(rest, b"too many open files")
                    || (starts_with_ascii_ci(rest, b"torch.distributed.elastic")
                        && (starts_with_ascii_ci(
                            rest,
                            b"torch.distributed.elastic.multiprocessing.errors",
                        ) || has_torch_elastic_indicator(bytes)))
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'u', b'n') => {
                if starts_with_ascii_ci(rest, b"uncaught exception")
                    || starts_with_ascii_ci(rest, b"unhandled exception")
                    || starts_with_ascii_ci(rest, b"unhandled system error")
                    || starts_with_ascii_ci(rest, b"unhandled cuda error")
                    || starts_with_ascii_ci(rest, b"undefined reference to ")
                    || starts_with_ascii_ci(rest, b"undefined symbol:")
                    || starts_with_ascii_ci(rest, b"unexpected end of file")
                    || starts_with_ascii_ci(rest, b"undefinedbehaviorsanitizer:")
                {
                    return LineDiagnosticKind::Fatal;
                }
            }
            (b'v', b'e') => {
                if !has_glibc_version
                    && (starts_with_ascii_ci(rest, b"version `glibc")
                        || starts_with_ascii_ci(rest, b"version 'glibc"))
                {
                    if has_not_found {
                        return LineDiagnosticKind::Fatal;
                    }
                    has_glibc_version = true;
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

fn fatal_continuation_for_line(line: &str) -> FatalContinuation {
    let body = strip_optional_rank_prefix(line);
    let trimmed = body.trim();
    let bytes = trimmed.as_bytes();
    if is_latex_fatal_header(trimmed) {
        return FatalContinuation::TexError {
            remaining: MAX_TEX_CONTINUATION_LINES,
        };
    }
    if contains_cpp_or_compiler_exception_header(bytes)
        || contains_resolve_package_not_found(bytes)
        || contains_ascii_ci(bytes, b"no solution found when resolving dependencies")
    {
        return FatalContinuation::ExceptionDetail {
            remaining: MAX_FATAL_CONTINUATION_LINES,
            is_validation: false,
        };
    }
    if is_rustc_error_header(trimmed) {
        return FatalContinuation::RustcSpan {
            remaining: MAX_FATAL_CONTINUATION_LINES,
        };
    }
    if contains_error_or_exception_colon(bytes) {
        let is_validation = contains_ascii_ci(bytes, b"validationerror:");
        return FatalContinuation::ExceptionDetail {
            remaining: MAX_FATAL_CONTINUATION_LINES,
            is_validation,
        };
    }
    FatalContinuation::None
}

fn contains_cpp_or_compiler_exception_header(bytes: &[u8]) -> bool {
    contains_ascii_ci(bytes, b"terminate called after throwing")
        || contains_ascii_ci(bytes, b"terminate called without an active exception")
        || contains_backend_compiler_failed(bytes)
        || contains_sanitizer_fatal(bytes)
}

fn contains_sanitizer_fatal(bytes: &[u8]) -> bool {
    contains_ascii_ci(bytes, b"addresssanitizer:")
        || contains_ascii_ci(bytes, b"undefinedbehaviorsanitizer:")
        || contains_ascii_ci(bytes, b"threadsanitizer:")
        || contains_ascii_ci(bytes, b"memorysanitizer:")
        || contains_ascii_ci(bytes, b"leaksanitizer:")
}

fn has_failed_after_assertion(tail: &[u8]) -> bool {
    let mut offset = 0;
    while offset < tail.len() {
        let Some(rel) = find_ascii_ci(&tail[offset..], b" failed") else {
            return false;
        };
        let end = offset + rel + 7;
        if end == tail.len()
            || matches!(tail[end], b'.' | b':' | b',')
            || tail[end].is_ascii_whitespace()
        {
            return true;
        }
        offset += rel + 1;
    }
    false
}

fn matches_backend_compiler_failed_at(bytes: &[u8], idx: usize) -> bool {
    let needle = b"backendcompilerfailed";
    let end = idx + needle.len();
    if end > bytes.len() || !bytes[idx..end].eq_ignore_ascii_case(needle) {
        return false;
    }
    let left_ok =
        idx == 0 || matches!(bytes[idx - 1], b'.' | b'[') || bytes[idx - 1].is_ascii_whitespace();
    let right_ok = end == bytes.len() || bytes[end] == b':' || bytes[end].is_ascii_whitespace();
    left_ok && right_ok
}

fn contains_backend_compiler_failed(bytes: &[u8]) -> bool {
    let mut offset = 0;
    while offset < bytes.len() {
        let Some(rel) = find_ascii_ci(&bytes[offset..], b"backendcompilerfailed") else {
            return false;
        };
        let pos = offset + rel;
        if matches_backend_compiler_failed_at(bytes, pos) {
            return true;
        }
        offset = pos + 1;
    }
    false
}

fn is_latex_fatal_header(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if !bytes.starts_with(b"! ") {
        return false;
    }
    let rest = &bytes[2..];
    starts_with_ascii_ci(rest, b"undefined control sequence")
        || starts_with_ascii_ci(rest, b"emergency stop")
        || starts_with_ascii_ci(rest, b"missing $ inserted")
        || starts_with_ascii_ci(rest, b"extra }, or forgotten $")
        || starts_with_ascii_ci(rest, b"misplaced alignment tab")
        || starts_with_ascii_ci(rest, b"runaway argument")
        || starts_with_ascii_ci(rest, b"file ended while scanning")
        || starts_with_ascii_ci(rest, b"too many }'s")
        || starts_with_ascii_ci(rest, b"latex error:")
        || (starts_with_ascii_ci(rest, b"package ") && contains_ascii_ci(rest, b" error:"))
}

fn is_tex_line_pointer(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if !bytes.starts_with(b"l.") {
        return false;
    }
    let digits_end = consume_ascii_digits(bytes, 2);
    digits_end > 2 && (digits_end == bytes.len() || bytes[digits_end] == b' ')
}

fn is_apt_error_prefix(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("E: ") else {
        return false;
    };
    let rest_bytes = rest.as_bytes();
    if rest_bytes.len() < 8 || !rest_bytes[0].is_ascii_uppercase() {
        return false;
    }
    let first_word = rest.split_ascii_whitespace().next().unwrap_or("");
    first_word.len() >= 2
        && first_word
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || b == b'-')
}

fn is_npm_error_prefix(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if starts_with_ascii_ci(bytes, b"npm err!") {
        return true;
    }
    if starts_with_ascii_ci(bytes, b"npm error") {
        return bytes
            .get(9)
            .is_none_or(|&b| b.is_ascii_whitespace() || matches!(b, b':' | b'!'));
    }
    false
}

fn matches_fatal_colon_at(bytes: &[u8], idx: usize) -> bool {
    if !starts_with_ascii_ci(&bytes[idx..], b"fatal") {
        return false;
    }
    let left_ok =
        idx == 0 || bytes[idx - 1].is_ascii_whitespace() || matches!(bytes[idx - 1], b'[' | b':');
    if !left_ok {
        return false;
    }
    let mut pos = idx + 5;
    let max_end = pos.saturating_add(8).min(bytes.len());
    while pos < max_end && matches!(bytes[pos], b' ' | b'\t') {
        pos += 1;
    }
    pos < bytes.len() && bytes[pos] == b':'
}

fn matches_resolve_package_not_found_at(bytes: &[u8], idx: usize) -> bool {
    let needle = b"ResolvePackageNotFound:";
    let end = idx + needle.len();
    if end > bytes.len() || &bytes[idx..end] != needle {
        return false;
    }
    idx == 0 || !is_word_byte(bytes[idx - 1])
}

fn contains_resolve_package_not_found(bytes: &[u8]) -> bool {
    let needle = b"ResolvePackageNotFound:";
    if bytes.len() < needle.len() {
        return false;
    }
    let last_start = bytes.len() - needle.len();
    let mut i = 0;
    while i <= last_start {
        if bytes[i] == b'R' && matches_resolve_package_not_found_at(bytes, i) {
            return true;
        }
        i += 1;
    }
    false
}

pub(crate) fn is_curl_error_bytes(bytes: &[u8]) -> bool {
    if !starts_with_ascii_ci(bytes, b"curl: (") {
        return false;
    }
    let digits_end = consume_ascii_digits(bytes, 7);
    let digit_count = digits_end - 7;
    (1..=3).contains(&digit_count) && bytes.get(digits_end) == Some(&b')')
}

fn advance_fatal_continuation(
    state: FatalContinuation,
    line: &str,
    next_line: Option<&str>,
) -> Option<FatalContinuation> {
    let body = strip_optional_rank_prefix(line);
    match state {
        FatalContinuation::None => None,
        FatalContinuation::RustcSpan { remaining } => {
            if remaining == 0 || !is_rustc_snippet_line(body.trim()) {
                return None;
            }
            let next_remaining = remaining - 1;
            Some(if next_remaining == 0 {
                FatalContinuation::None
            } else {
                FatalContinuation::RustcSpan {
                    remaining: next_remaining,
                }
            })
        }
        FatalContinuation::ExceptionDetail {
            remaining,
            is_validation,
        } => {
            if remaining == 0 {
                return None;
            }
            let is_indented =
                (body.starts_with(' ') || body.starts_with('\t')) && !body.trim().is_empty();
            let is_validation_field = is_validation
                && is_validation_field_path_line(body)
                && next_line.is_some_and(is_indented_validation_detail_line);
            if !is_indented && !is_validation_field {
                return None;
            }
            let next_remaining = remaining - 1;
            Some(if next_remaining == 0 {
                FatalContinuation::None
            } else {
                FatalContinuation::ExceptionDetail {
                    remaining: next_remaining,
                    is_validation,
                }
            })
        }
        FatalContinuation::TexError { remaining } => {
            if remaining == 0 {
                return None;
            }
            let trimmed = body.trim();
            if trimmed.is_empty() {
                return None;
            }
            let is_tex_context = is_tex_line_pointer(trimmed)
                || body.starts_with("  ")
                || body.starts_with('\t')
                || trimmed.starts_with("<*> ")
                || trimmed.starts_with("<argument> ")
                || trimmed.starts_with("<recently read> ");
            if !is_tex_context {
                return None;
            }
            let next_remaining = remaining - 1;
            Some(if next_remaining == 0 {
                FatalContinuation::None
            } else {
                FatalContinuation::TexError {
                    remaining: next_remaining,
                }
            })
        }
    }
}

fn is_rustc_error_header(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    starts_with_ascii_ci(bytes, b"error:")
        || (starts_with_ascii_ci(bytes, b"error[") && contains_ascii_ci(bytes, b"]:"))
}

fn is_rustc_snippet_line(trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return false;
    }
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
    if digits_end == 0 {
        return false;
    }
    let mut j = digits_end;
    while j < bytes.len() && bytes[j] == b' ' {
        j += 1;
    }
    j < bytes.len()
        && bytes[j] == b'|'
        && (j + 1 == bytes.len() || matches!(bytes[j + 1], b' ' | b'\t'))
}

fn is_validation_field_path_line(body: &str) -> bool {
    if body.starts_with(' ') || body.starts_with('\t') {
        return false;
    }
    let trimmed = body.trim_end();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return false;
    }
    trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'[' | b']' | b'/'))
}

fn is_indented_validation_detail_line(line: &str) -> bool {
    let body = strip_optional_rank_prefix(line);
    if !(body.starts_with(' ') || body.starts_with('\t')) {
        return false;
    }
    let trimmed = body.trim();
    !trimmed.is_empty()
        && (trimmed.contains("[type=") || trimmed.contains("For further information visit"))
}

fn strip_optional_rank_prefix(line: &str) -> &str {
    let bytes = line.as_bytes();
    let Some(&first) = bytes.first() else {
        return line;
    };
    if first == b'[' {
        if bytes.len() >= 7 && bytes[1..5].eq_ignore_ascii_case(b"rank") {
            let digits_end = consume_ascii_digits(bytes, 5);
            if digits_end > 5 && bytes.get(digits_end) == Some(&b']') {
                let mut end = digits_end + 1;
                if bytes.get(end) == Some(&b':') {
                    end += 1;
                }
                return line[end..].strip_prefix(' ').unwrap_or(&line[end..]);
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
                    return line[stream_end..]
                        .strip_prefix(' ')
                        .unwrap_or(&line[stream_end..]);
                }
            }
        }
        return line;
    }
    if matches!(first, b'r' | b'R') && bytes.len() >= 6 && bytes[..4].eq_ignore_ascii_case(b"rank")
    {
        let mut idx = 4;
        if bytes.get(idx) == Some(&b' ') {
            idx += 1;
        }
        let digits_end = consume_ascii_digits(bytes, idx);
        if digits_end > idx && bytes.get(digits_end) == Some(&b':') {
            let end = digits_end + 1;
            return line[end..].strip_prefix(' ').unwrap_or(&line[end..]);
        }
    }
    line
}

fn consume_ascii_digits(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i
}

fn is_pytest_assertion_diff_body(body: &str) -> bool {
    let remainder = body
        .strip_prefix("E   ")
        .or_else(|| body.strip_prefix("E\t"));
    remainder.is_some_and(|tail| !tail.trim().is_empty())
}

fn is_gnu_make_fatal(bytes: &[u8]) -> bool {
    if !starts_with_ascii_ci(bytes, b"make") {
        return false;
    }
    let rest = &bytes[4..];
    if rest.starts_with(b": *** ") {
        return true;
    }
    if rest.first() != Some(&b'[') {
        return false;
    }
    let digits_end = consume_ascii_digits(rest, 1);
    digits_end > 1 && rest[digits_end..].starts_with(b"]: *** ")
}

fn matches_siftrun_fatal_tag(rest: &[u8]) -> bool {
    if !starts_with_ascii_ci(rest, b"[siftrun]") {
        return false;
    }
    let mut pos = 9;
    while pos < rest.len() && matches!(rest[pos], b' ' | b'\t') {
        pos += 1;
    }
    let after = &rest[pos..];
    starts_with_ascii_ci(after, b"terminated_by_signal")
        || starts_with_ascii_ci(after, b"execution_error:")
        || starts_with_ascii_ci(after, b"execution_timeout:")
        || starts_with_ascii_ci(after, b"process exited silently")
}

fn has_struct_key_guard(prefix: &[u8]) -> bool {
    if prefix.contains(&b'\'') || prefix.contains(&b'"') {
        return true;
    }
    if let Some(pos) = find_ascii_ci(prefix, b"key ") {
        return pos == 0 || !is_word_byte(prefix[pos - 1]);
    }
    false
}

fn is_python_file_line_header(line: &str) -> bool {
    let body = strip_optional_rank_prefix(line);
    let trimmed = body.trim_start();
    let Some(rest) = trimmed.strip_prefix("File \"") else {
        return false;
    };
    let Some(close_quote) = rest.find('"') else {
        return false;
    };
    if close_quote == 0 {
        return false;
    }
    let after_quote = &rest[close_quote + 1..];
    let Some(after_line) = after_quote.strip_prefix(", line ") else {
        return false;
    };
    let bytes = after_line.as_bytes();
    let digits = consume_ascii_digits(bytes, 0);
    digits > 0
        && (digits == bytes.len() || bytes[digits] == b',' || bytes[digits].is_ascii_whitespace())
}

fn find_bare_syntax_error_end<S: AsRef<str>>(lines: &[S], start_idx: usize) -> Option<usize> {
    let end_exclusive = (start_idx + 7).min(lines.len());
    for (offset, raw_cand) in lines[start_idx + 1..end_exclusive].iter().enumerate() {
        let cand = raw_cand.as_ref();
        if is_bare_syntax_error_terminator(cand) {
            return Some(start_idx + 1 + offset);
        }
        if is_bare_syntax_intervening_line(cand) {
            continue;
        }
        return None;
    }
    None
}

fn is_bare_syntax_error_terminator(line: &str) -> bool {
    let body = strip_optional_rank_prefix(line);
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.starts_with("SyntaxError:")
        || trimmed.starts_with("IndentationError:")
        || trimmed.starts_with("TabError:")
        || trimmed == "SyntaxError"
        || trimmed == "IndentationError"
        || trimmed == "TabError"
    {
        return true;
    }
    !body.starts_with(' ')
        && !body.starts_with('\t')
        && contains_error_or_exception_colon(trimmed.as_bytes())
        && classify_non_traceback_line(line) == LineDiagnosticKind::Fatal
}

fn is_bare_syntax_intervening_line(line: &str) -> bool {
    let body = strip_optional_rank_prefix(line);
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.bytes().all(|b| matches!(b, b'^' | b'~' | b' ')) {
        return true;
    }
    body.starts_with(' ') || body.starts_with('\t')
}

fn contains_error_or_exception_colon(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i + 5 < bytes.len() {
        if bytes[i] == b'E' {
            if bytes[i + 1] == b'r'
                && matches_error_class_at(bytes, i, b"Error")
                && bytes[i + 5] == b':'
            {
                return true;
            }
            if i + 9 < bytes.len()
                && bytes[i + 1] == b'x'
                && matches_error_class_at(bytes, i, b"Exception")
                && bytes[i + 9] == b':'
            {
                return true;
            }
        }
        i += 1;
    }
    false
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
    let indicators: [&[u8]; 11] = [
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
        b"preempt",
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

fn matches_shell_pid_termination_at(
    bytes: &[u8],
    idx: usize,
    word_len: usize,
    has_shell_prefix: bool,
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
    has_shell_prefix
        && matches!(
            bytes[digits_start - 1],
            b' ' | b'\t' | b':' | b'[' | b'(' | b'='
        )
}

fn matches_shell_aborted_at(bytes: &[u8], idx: usize, has_shell_prefix: bool) -> bool {
    let n = bytes.len();
    let after_idx = idx + 7;
    if idx == 0 && after_idx == n {
        return true;
    }
    matches_shell_pid_termination_at(bytes, idx, 7, has_shell_prefix)
}

fn matches_shell_killed_at(bytes: &[u8], idx: usize, has_shell_prefix: bool) -> bool {
    let n = bytes.len();
    let after_idx = idx + 6;
    if idx == 0 && (after_idx == n || matches!(bytes[after_idx], b' ' | b'\t')) {
        return true;
    }
    if after_idx == n && idx >= 2 && bytes[idx - 1] == b' ' && matches!(bytes[idx - 2], b':' | b')')
    {
        return true;
    }
    matches_shell_pid_termination_at(bytes, idx, 6, has_shell_prefix)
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

pub(crate) fn parse_torch_cpp_log_header(trimmed: &str) -> Option<(u8, &str, &str)> {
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

pub(crate) fn is_benign_torch_cpp_info_line(trimmed: &str) -> bool {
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

pub(crate) fn contains_alnum_word_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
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

#[cfg(test)]
mod unit_tests {
    use super::{MAX_FATAL_CONTINUATION_LINES, analyze_diagnostics};

    #[test]
    fn protects_einops_and_pydantic_continuations_and_resets_on_blank_or_non_matching() {
        let lines = vec![
            "einops.EinopsError: Error while processing rearrange pattern b n (h d) -> b h n d.",
            "  Input tensor shape: (4, 128, 768). Additional info: h=16 d=64.",
            "  Shape mismatch, can't divide axis of length 768 in chunks of 1024",
            "",
            "  unrelated indented line after blank",
            "pydantic_core._pydantic_core.ValidationError: 2 validation errors for ModelConfig",
            "hidden_size",
            "  Input should be a valid integer [type=int_parsing, input_value='auto']",
            "    For further information visit https://errors.pydantic.dev/2.10/v/int_parsing",
            "num_heads",
            "  Field required [type=missing, input_value={}]",
            "teardown_token",
            "normal teardown line",
        ];

        let diag = analyze_diagnostics(&lines, 0, 0);
        assert!(diag.has_fatal_trace);
        assert_eq!(
            diag.protected_lines,
            vec![
                true, true, true, false, false, true, true, true, true, true, true, false, false,
            ]
        );
    }

    #[test]
    fn protects_rustc_spans_abseil_xla_fatals_and_caps_at_twelve_lines() {
        let lines = vec![
            "error[E0308]: mismatched types",
            "  --> crates/kernel/src/attn.rs:88:17",
            "   |",
            "88 |     let scale: f32 = head_dim;",
            "   |                ---   ^^^^^^^^ expected f32, found usize",
            "   = note: expected `f32`, found `usize`",
            "   = help: try `head_dim as f32`",
            "normal build tail",
            "F1230 23:00:01.123456 12345 pjrt_client.cc:412] Check failed: device_count > 0",
            "E1230 23:00:01.124000 12345 xla_compiler.cc:901] FAILED_PRECONDITION: DNN init failed",
            "E1230 23:00:01.125000 12345 allocator.cc:210] RESOURCE_EXHAUSTED: OOM",
            "E1230 23:00:01.126000 12345 storage.cc:77] DATA_LOSS: bad crc",
        ];

        let diag = analyze_diagnostics(&lines, 0, 0);
        assert!(diag.has_fatal_trace);
        assert_eq!(
            diag.protected_lines,
            vec![
                true, true, true, true, true, true, true, false, true, true, true, true,
            ]
        );

        let mut rustc_capped = vec!["error: long span".to_owned()];
        for idx in 1..=15 {
            rustc_capped.push(format!("{idx} |     let v_{idx} = {idx};"));
        }
        let capped_diag = analyze_diagnostics(&rustc_capped, 0, 0);
        assert!(capped_diag.has_fatal_trace);
        assert_eq!(capped_diag.protected_lines.len(), rustc_capped.len());
        assert!(capped_diag.protected_lines[0]);
        for (idx, &protected) in capped_diag
            .protected_lines
            .iter()
            .enumerate()
            .take(MAX_FATAL_CONTINUATION_LINES + 1)
            .skip(1)
        {
            assert!(
                protected,
                "expected continuation line {idx} to be protected"
            );
        }
        for (idx, &protected) in capped_diag
            .protected_lines
            .iter()
            .enumerate()
            .take(rustc_capped.len())
            .skip(MAX_FATAL_CONTINUATION_LINES + 1)
        {
            assert!(!protected, "expected line {idx} past cap to be unprotected");
        }
    }

    #[test]
    fn classifies_archive_unpack_fatals_case_insensitively() {
        let lines = vec![
            "normal unpack step",
            "tar: Error is not recoverable: exiting now",
            "gzip: stdin: unexpected end of file",
            "unzip: cannot find zipfile directory in one of dataset.zip",
            "tar: CORRUPT ARCHIVE detected in shard_01.tar.gz",
            "normal trailing line",
        ];

        let diag = analyze_diagnostics(&lines, 0, 0);
        assert!(diag.has_fatal_trace);
        assert_eq!(
            diag.protected_lines,
            vec![false, true, true, true, true, false]
        );
    }

    #[test]
    fn classifies_cpp_cuda_dynamo_sanitizer_curl_and_sigfpe_fatals_with_continuations() {
        let lines = vec![
            "INFO warmup batch 0 loss=1.23",
            "python: aten/src/ATen/native/cuda/Indexing.cu:1289: indexSelectLargeIndex: block: [0,0,0], thread: [0,0,0] Assertion `srcIndex < srcSelectDimSize` failed.",
            "a.out: main.c:10: main: Assertion 'x > 0' failed.",
            "Assertion failed: expected non-null buffer",
            "Assertion 'failed_count == 0' failed.",
            "terminate called after throwing an instance of 'c10::Error'",
            "  what():  CUDA allocator failed to reserve 4096 MiB",
            "terminate called without an active exception",
            "  aborted inside destructor",
            "torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised:",
            "  Lowering failure in custom_flash_op(q, k, v)",
            "==12345==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602000000014",
            "    #0 0x7f123456 in flash_fwd_kernel csrc/flash_attn.cu:88",
            "    #1 0x7f123999 in launch_kernel csrc/launcher.cu:42",
            "SUMMARY: UndefinedBehaviorSanitizer: signed-integer-overflow main.cpp:12",
            "WARNING: ThreadSanitizer: data race on address 0x7b0400000010",
            "==99==WARNING: MemorySanitizer: use-of-uninitialized-value",
            "ERROR: LeakSanitizer: detected memory leaks",
            "    #0 0x55aa1122 in alloc_scratch src/mem.cc:19",
            "curl: (6) Could not resolve host: datasets.example.invalid",
            "[rank0]: curl: (22) The requested URL returned error: 404",
            "CURL: (100) upstream gateway timeout",
            "Floating point exception (core dumped)",
            "Program received signal SIGFPE, Arithmetic exception.",
            "INFO normal teardown complete",
        ];

        let diag = analyze_diagnostics(&lines, 0, 0);
        assert!(diag.has_fatal_trace);
        let mut expected = vec![true; lines.len()];
        expected[0] = false;
        expected[lines.len() - 1] = false;
        assert_eq!(diag.protected_lines, expected);
    }

    #[test]
    fn avoids_false_positives_on_non_fatal_assertion_compiler_curl_and_sigfpe_lines() {
        let lines = vec![
            "INFO test assertion passed for all 64 samples",
            "INFO my_assertion failed. ignored custom identifier",
            "INFO assertion 'x' failed_gracefully with fallback",
            "INFO myBackendCompilerFailed: shadowed symbol",
            "INFO BackendCompilerFailedHandler: registered hook",
            "INFO Floating point exceptions are disabled on this target",
            "INFO registered my_sigfpe_handler for telemetry",
            "curl: () malformed error code",
            "curl: (1234) out of range error code",
            "curl: (22x) non-numeric error code",
            "Epoch 4: 100%|██████████| 250/250 [00:42<00:00,  5.92it/s, v_num=0, train_loss=0.312, val_acc=0.924]",
        ];

        let diag = analyze_diagnostics(&lines, 0, 0);
        assert!(!diag.has_fatal_trace);
        assert!(diag.protected_lines.iter().all(|&p| !p));
    }

    #[test]
    fn classifies_infra_and_signal_fatals_linearly_without_prose_false_positives() {
        let fatal_lines = vec![
            "OSError: [Errno 28] No space left on device",
            "No space left on device",
            "Disk quota exceeded",
            "git@github.com: Permission denied (publickey).",
            "/mnt/data/train.pt: Permission denied",
            "Aborted",
            "run.sh: line 12: 4512 Aborted   python train.py",
            "4512 Aborted (core dumped)",
            "mpirun noticed that process rank 3 with PID 0 on node gpu-02 exited on signal 9 (Killed).",
        ];
        let fatal_diag = analyze_diagnostics(&fatal_lines, 0, 0);
        assert!(fatal_diag.has_fatal_trace);
        assert!(fatal_diag.protected_lines.iter().all(|&p| p));

        let repeated_aborted = format!("INFO {}", "1 aborted ".repeat(2048));
        let benign_lines = vec![
            "user aborted cleanly",
            "operation aborted",
            "request aborted by client",
            "permission denied errors are caught",
            repeated_aborted.as_str(),
        ];
        let benign_diag = analyze_diagnostics(&benign_lines, 0, 0);
        assert!(!benign_diag.has_fatal_trace);
        assert!(benign_diag.protected_lines.iter().all(|&p| !p));
    }
}
