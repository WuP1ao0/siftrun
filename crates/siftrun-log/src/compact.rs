use std::collections::HashMap;

use crate::diagnostic::{
    analyze_diagnostics, contains_alnum_word_ci, contains_ascii_ci, is_benign_torch_cpp_info_line,
    parse_torch_cpp_log_header, starts_with_ascii_ci,
};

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
            if cur_tmpl == "<NN_MODULE_LAYER>" && is_indented_closing_paren(candidate) {
                tmpl_end += 1;
                continue;
            }
            line_template_into(candidate, &mut next_tmpl);
            if templates_match_for_folding(&cur_tmpl, &next_tmpl) {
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
            if tail == head || is_head_only_boilerplate_template(&cur_tmpl) {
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
    if let Some(canonical) = canonical_boilerplate_template(line) {
        out.push_str(canonical);
        return;
    }
    if out.capacity() < line.len() {
        out.reserve(line.len() - out.capacity());
    }

    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut span_start = 0;

    while i < len {
        let b = bytes[i];

        if b == b'%'
            && i + 1 < len
            && bytes[i + 1] == b'|'
            && let Some(close_idx) = find_progress_bar_close(bytes, i + 2)
        {
            if span_start < i {
                out.push_str(&line[span_start..i]);
            }
            normalize_space_before_pct_bar(out);
            out.push_str("%|<B>|");
            i = close_idx + 1;
            span_start = i;
            continue;
        }

        if b == b'=' || b == b'#' || (b == 0xE2 && is_utf8_progress_bar_at(bytes, i)) {
            if span_start < i {
                out.push_str(&line[span_start..i]);
            }
            let run_start = i;
            let first_len = progress_bar_char_len_at(bytes, i);
            let mut has_utf8_bar = first_len == 3;
            let mut run = 1usize;
            i += first_len;
            while i < len {
                let next_len = progress_bar_char_len_at(bytes, i);
                if next_len > 0 {
                    if next_len == 3 {
                        has_utf8_bar = true;
                    }
                    run += 1;
                    i += next_len;
                } else {
                    break;
                }
            }
            if has_utf8_bar {
                let ws_start = i;
                while i < len && bytes[i] == b' ' {
                    i += 1;
                }
                let trailing_spaces = i - ws_start;
                if run >= 3 || (trailing_spaces >= 1 && run + trailing_spaces >= 3) {
                    normalize_space_before_inline_bar(out);
                    out.push_str("<B>");
                    if trailing_spaces > 0 && i < len {
                        out.push(' ');
                    }
                } else {
                    out.push_str(&line[run_start..i]);
                }
            } else if run >= 3 {
                out.push_str("<B>");
            } else {
                out.push_str(&line[run_start..i]);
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

    if i < len && bytes[i] == b'%' && !(i + 1 < len && bytes[i + 1] == b'|') {
        i += 1;
    }

    i
}

fn canonical_boilerplate_template(line: &str) -> Option<&'static str> {
    let trimmed = line.trim_start();
    let bytes = trimmed.as_bytes();
    if bytes.is_empty() {
        return None;
    }

    match bytes[0] {
        b'%' if is_curl_progress_header_1(trimmed) && !contains_build_error_keyword(bytes) => {
            return Some("<PKG_DOWNLOAD>");
        }
        b'+' if !contains_build_error_keyword(bytes) => {
            if is_uv_install_package_line(trimmed) {
                return Some("<UV_INSTALL>");
            }
            if is_mamba_txn_row_line(trimmed) {
                return Some("<MAMBA_TXN>");
            }
        }
        b'-' => {
            if is_uv_install_package_line(trimmed) && !contains_build_error_keyword(bytes) {
                return Some("<UV_INSTALL>");
            }
            if is_cmake_configure_chatter_line(trimmed) {
                return Some("<CMAKE_CONFIGURE>");
            }
            if is_curl_progress_row(trimmed) && !contains_build_error_keyword(bytes) {
                return Some("<PKG_DOWNLOAD>");
            }
        }
        b'#' if is_docker_buildkit_step_line(trimmed)
            && !contains_docker_build_error_keyword(bytes) =>
        {
            return Some("<DOCKER_BUILD_STEP>");
        }
        b'0'..=b'9' => {
            if is_ray_timestamped_info_line(trimmed) {
                return Some("<RAY_INFO>");
            }
            if is_xla_tf_info_chatter_line(trimmed) {
                return Some("<XLA_TF_INFO>");
            }
            if is_docker_layer_line(trimmed) && !contains_build_error_keyword(bytes) {
                return Some("<DOCKER_LAYER>");
            }
            if is_wget_dot_progress_line(trimmed) && !contains_build_error_keyword(bytes) {
                return Some("<PKG_DOWNLOAD>");
            }
            if is_curl_progress_row(trimmed) && !contains_build_error_keyword(bytes) {
                return Some("<PKG_DOWNLOAD>");
            }
        }
        b'A' if !contains_build_error_keyword(bytes) => {
            if trimmed.starts_with("AUTOTUNE ") {
                return Some("<INDUCTOR_AUTOTUNE>");
            }
            if trimmed.starts_with("All model checkpoint weights were used when initializing") {
                return Some("<HF_INIT_INFO>");
            }
        }
        b'a'..=b'f' => {
            if is_inductor_autotune_kernel_row(line, trimmed)
                && !contains_build_error_keyword(bytes)
            {
                return Some("<INDUCTOR_AUTOTUNE>");
            }
            if is_docker_layer_line(trimmed) && !contains_build_error_keyword(bytes) {
                return Some("<DOCKER_LAYER>");
            }
            if trimmed.starts_with("extracting: ") && !contains_build_error_keyword(bytes) {
                return Some("<EXTRACT_PKG>");
            }
            if is_cloud_shard_sync_line(trimmed) {
                return Some("<CLOUD_SYNC>");
            }
        }
        b'R' => {
            if trimmed.starts_with("Requirement already satisfied:") {
                return Some("<PIP_SATISFIED>");
            }
            if is_git_progress_line(trimmed) && !contains_build_error_keyword(bytes) {
                return Some("<GIT_PROGRESS>");
            }
            if is_cloud_shard_sync_line(trimmed) {
                return Some("<CLOUD_SYNC>");
            }
        }
        b'C' => {
            if trimmed.starts_with("Collecting ") && !contains_error_or_failed(bytes) {
                return Some("<PKG_DOWNLOAD>");
            }
            if trimmed.starts_with("Created wheel for ") && !contains_build_error_keyword(bytes) {
                return Some("<PIP_WHEEL>");
            }
            if (trimmed.starts_with("Compiling ") || trimmed.starts_with("Checking "))
                && contains_cargo_version_tag(bytes)
                && !contains_build_error_keyword(bytes)
            {
                return Some("<CARGO_BUILD>");
            }
            if is_git_progress_line(trimmed) && !contains_build_error_keyword(bytes) {
                return Some("<GIT_PROGRESS>");
            }
            if is_cloud_shard_sync_line(trimmed) {
                return Some("<CLOUD_SYNC>");
            }
        }
        b'D' => {
            if trimmed.starts_with("Downloading ") && !contains_error_or_failed(bytes) {
                return Some("<PKG_DOWNLOAD>");
            }
            if trimmed.starts_with("Downloaded ")
                && contains_cargo_version_tag(bytes)
                && !contains_build_error_keyword(bytes)
            {
                return Some("<CARGO_BUILD>");
            }
            if is_curl_progress_header_2(trimmed) && !contains_build_error_keyword(bytes) {
                return Some("<PKG_DOWNLOAD>");
            }
        }
        b'U' => {
            if trimmed.starts_with("Using cached ") && !contains_error_or_failed(bytes) {
                return Some("<PKG_DOWNLOAD>");
            }
            if trimmed.starts_with("Unpacking ") && !contains_build_error_keyword(bytes) {
                return Some("<APT_UNPACK>");
            }
            if is_git_progress_line(trimmed) && !contains_build_error_keyword(bytes) {
                return Some("<GIT_PROGRESS>");
            }
            if is_cloud_shard_sync_line(trimmed) {
                return Some("<CLOUD_SYNC>");
            }
        }
        b'P' if trimmed.starts_with("Preparing to unpack ")
            && !contains_build_error_keyword(bytes) =>
        {
            return Some("<APT_UNPACK>");
        }
        b'S' => {
            if trimmed.starts_with("Selecting previously unselected package ")
                && !contains_build_error_keyword(bytes)
            {
                return Some("<APT_SELECT>");
            }
            if trimmed.starts_with("Setting up ") && !contains_build_error_keyword(bytes) {
                return Some("<APT_SETUP>");
            }
            if trimmed.starts_with("Scanning dependencies of target ")
                && !contains_build_error_keyword(bytes)
            {
                return Some("<BUILD_STEP>");
            }
            if trimmed.starts_with("Stored in directory: ") && !contains_build_error_keyword(bytes)
            {
                return Some("<PIP_WHEEL>");
            }
            if trimmed.starts_with("Some weights of ")
                && trimmed.contains(" were not initialized")
                && !contains_build_error_keyword(bytes)
            {
                return Some("<HF_INIT_INFO>");
            }
            if trimmed.starts_with("Special tokens have been added in the vocabulary")
                && !contains_build_error_keyword(bytes)
            {
                return Some("<HF_INIT_INFO>");
            }
        }
        b'W' if trimmed.starts_with("WARNING: Running pip as the 'root' user")
            && !contains_build_error_keyword(bytes) =>
        {
            return Some("<PIP_NOTICE>");
        }
        b'Y' if trimmed.starts_with("You should probably TRAIN this model")
            && !contains_build_error_keyword(bytes) =>
        {
            return Some("<HF_INIT_INFO>");
        }
        b'G' => {
            if is_lightning_init_boilerplate_line(trimmed) {
                return Some("<LIGHTNING_INIT>");
            }
            if is_apt_get_line(bytes) && !contains_build_error_keyword(bytes) {
                return Some("<APT_GET>");
            }
        }
        b'H' | b'M' | b'T' if is_lightning_init_boilerplate_line(trimmed) => {
            return Some("<LIGHTNING_INIT>");
        }
        b'[' => {
            if is_hf_logger_info_line(trimmed) {
                return Some("<HF_LOGGER_INFO>");
            }
            if is_torch_cpp_info_line(trimmed) {
                return Some("<TORCH_CPP_INFO>");
            }
            if !contains_build_error_keyword(bytes) {
                if is_deepspeed_info_chatter_line(trimmed) {
                    return Some("<DEEPSPEED_INFO>");
                }
                if is_prefixed_build_step(trimmed) {
                    return Some("<BUILD_STEP>");
                }
                if starts_with_ascii_ci(bytes, b"[notice] ") {
                    return Some("<PIP_NOTICE>");
                }
            }
        }
        b'(' => {
            if is_vllm_info_chatter_line(trimmed) {
                return Some("<VLLM_INFO>");
            }
            if is_ray_actor_info_chatter_line(trimmed) {
                return Some("<RAY_INFO>");
            }
            if is_nn_module_child_layer_line(line, trimmed) {
                return Some("<NN_MODULE_LAYER>");
            }
        }
        b'B' if !contains_build_error_keyword(bytes) => {
            if is_bare_build_object_step(trimmed) {
                return Some("<BUILD_STEP>");
            }
            if trimmed.starts_with("Building wheel for ")
                && !contains_ascii_ci(bytes, b"status 'error'")
                && !contains_ascii_ci(bytes, b"status \"error\"")
            {
                return Some("<PIP_WHEEL>");
            }
        }
        b'L' => {
            if is_lightning_init_boilerplate_line(trimmed) {
                return Some("<LIGHTNING_INIT>");
            }
            if is_bare_link_step(trimmed) && !contains_build_error_keyword(bytes) {
                return Some("<BUILD_STEP>");
            }
        }
        b'I' => {
            if is_lightning_init_boilerplate_line(trimmed) {
                return Some("<LIGHTNING_INIT>");
            }
            if is_xla_tf_info_chatter_line(trimmed) {
                return Some("<XLA_TF_INFO>");
            }
            if is_vllm_info_chatter_line(trimmed) {
                return Some("<VLLM_INFO>");
            }
        }
        b'E' if trimmed.starts_with("Extracting ") && !contains_build_error_keyword(bytes) => {
            return Some("<EXTRACT_PKG>");
        }
        b'i' if trimmed.starts_with("inflating: ") && !contains_build_error_keyword(bytes) => {
            return Some("<EXTRACT_PKG>");
        }
        b'x' if is_tar_extract_line(trimmed) && !contains_build_error_keyword(bytes) => {
            return Some("<EXTRACT_PKG>");
        }
        b't' => {
            if is_inductor_autotune_kernel_row(line, trimmed)
                && !contains_build_error_keyword(bytes)
            {
                return Some("<INDUCTOR_AUTOTUNE>");
            }
            if trimmed.starts_with("test ")
                && trimmed.trim_end().ends_with(" ... ok")
                && !contains_build_error_keyword(bytes)
            {
                return Some("<TEST_PASS>");
            }
        }
        b'u' if is_cloud_shard_sync_line(trimmed) => {
            return Some("<CLOUD_SYNC>");
        }
        b'w' => {
            if trimmed.starts_with("warnings.warn(") {
                return Some("<LIB_WARNING_CALL>");
            }
            if is_wandb_boilerplate_line(trimmed) {
                return Some("<WANDB_BOILERPLATE>");
            }
        }
        _ => {}
    }

    if is_nccl_info_chatter_line(trimmed) {
        return Some("<NCCL_INFO>");
    }

    if is_hf_file_download_progress_line(trimmed) && !contains_build_error_keyword(bytes) {
        return Some("<PKG_DOWNLOAD>");
    }

    if is_conda_progress_line(trimmed) && !contains_build_error_keyword(bytes) {
        return Some("<CONDA_PKG>");
    }

    if is_pytest_passing_line(trimmed) && !contains_build_error_keyword(bytes) {
        return Some("<TEST_PASS>");
    }

    if is_third_party_warning_line(trimmed) {
        return Some("<LIB_WARNING>");
    }

    None
}

fn templates_match_for_folding(a: &str, b: &str) -> bool {
    a == b
        || matches!(
            (a, b),
            ("<RAY_INFO>", "<VLLM_INFO>") | ("<VLLM_INFO>", "<RAY_INFO>")
        )
}

fn is_head_only_boilerplate_template(tmpl: &str) -> bool {
    matches!(
        tmpl,
        "<NCCL_INFO>"
            | "<XLA_TF_INFO>"
            | "<WANDB_BOILERPLATE>"
            | "<INDUCTOR_AUTOTUNE>"
            | "<DEEPSPEED_INFO>"
            | "<VLLM_INFO>"
            | "<RAY_INFO>"
            | "<LIGHTNING_INIT>"
            | "<NN_MODULE_LAYER>"
            | "<HF_LOGGER_INFO>"
            | "<TORCH_CPP_INFO>"
            | "<CLOUD_SYNC>"
            | "<MAMBA_TXN>"
    )
}

fn is_indented_closing_paren(line: &str) -> bool {
    line.starts_with("  ") && line.trim() == ")"
}

fn is_nn_module_child_layer_line(raw_line: &str, trimmed: &str) -> bool {
    if !raw_line.starts_with("  ") {
        return false;
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() < 7 || bytes[0] != b'(' {
        return false;
    }
    if contains_nn_module_excluded_keyword(bytes) {
        return false;
    }
    let mut i = 1;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-')) {
        i += 1;
    }
    if i == 1 || i + 3 > bytes.len() || &bytes[i..i + 3] != b"): " {
        return false;
    }
    i += 3;
    if i < bytes.len() && bytes[i].is_ascii_digit() {
        let count_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i > count_start && i + 3 <= bytes.len() && &bytes[i..i + 3] == b" x " {
            i += 3;
        } else {
            return false;
        }
    }
    if i >= bytes.len() || !bytes[i].is_ascii_uppercase() {
        return false;
    }
    i += 1;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    i < bytes.len() && bytes[i] == b'('
}

fn contains_nn_module_excluded_keyword(bytes: &[u8]) -> bool {
    contains_ascii_ci(bytes, b"error")
        || contains_ascii_ci(bytes, b"fatal")
        || contains_ascii_ci(bytes, b"warn")
        || contains_ascii_ci(bytes, b"exception")
        || contains_ascii_ci(bytes, b"traceback")
        || contains_ascii_ci(bytes, b"failed")
        || contains_alnum_word_ci(bytes, b"oom")
        || contains_alnum_word_ci(bytes, b"nan")
        || contains_alnum_word_ci(bytes, b"inf")
}

fn is_ray_timestamped_info_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if bytes.len() < 32
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes[10] != b' '
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return false;
    }
    if !(bytes[0..4].iter().all(u8::is_ascii_digit)
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && bytes[8..10].iter().all(u8::is_ascii_digit)
        && bytes[11..13].iter().all(u8::is_ascii_digit)
        && bytes[14..16].iter().all(u8::is_ascii_digit)
        && bytes[17..19].iter().all(u8::is_ascii_digit))
    {
        return false;
    }
    let mut i = 19;
    if i < bytes.len() && matches!(bytes[i], b',' | b'.') {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return false;
        }
    }
    let ws_start = i;
    while i < bytes.len() && matches!(bytes[i], b'\t' | b' ') {
        i += 1;
    }
    if i == ws_start || !bytes[i..].starts_with(b"INFO") {
        return false;
    }
    i += 4;
    let ws2_start = i;
    while i < bytes.len() && matches!(bytes[i], b'\t' | b' ') {
        i += 1;
    }
    if i == ws2_start {
        return false;
    }
    let file_start = i;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b':' {
        i += 1;
    }
    if i < file_start + 4
        || i >= bytes.len()
        || bytes[i] != b':'
        || !trimmed[file_start..i].ends_with(".py")
    {
        return false;
    }
    i += 1;
    let line_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == line_start || !bytes[i..].starts_with(b" -- ") {
        return false;
    }
    !contains_deepspeed_vllm_excluded_keyword(bytes)
}

fn is_ray_actor_info_chatter_line(trimmed: &str) -> bool {
    if !trimmed.starts_with('(') {
        return false;
    }
    let Some(close_pos) = trimmed.find(')') else {
        return false;
    };
    if !(6..=96).contains(&close_pos) {
        return false;
    }
    let tag = &trimmed[1..close_pos];
    if tag.contains(['[', ']']) {
        return false;
    }
    let Some(pid_pos) = tag.find("pid=") else {
        return false;
    };
    if pid_pos == 0
        || tag.as_bytes()[pid_pos - 1] != b' '
        || !tag
            .as_bytes()
            .get(pid_pos + 4)
            .is_some_and(u8::is_ascii_digit)
    {
        return false;
    }
    let rest = trimmed[close_pos + 1..].trim_start_matches([' ', '\t']);
    if !(rest.starts_with("INFO ") || rest.starts_with("INFO\t")) {
        return false;
    }
    !contains_deepspeed_vllm_excluded_keyword(trimmed.as_bytes())
}

fn is_lightning_init_boilerplate_line(trimmed: &str) -> bool {
    let matched = trimmed.starts_with("GPU available: ")
        || trimmed.starts_with("TPU available: ")
        || trimmed.starts_with("HPU available: ")
        || trimmed.starts_with("MPS available: ")
        || trimmed.starts_with("Initializing distributed: GLOBAL_RANK:")
        || is_lightning_local_rank_line(trimmed);
    matched && !contains_deepspeed_vllm_excluded_keyword(trimmed.as_bytes())
}

fn is_lightning_local_rank_line(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("LOCAL_RANK: ") else {
        return false;
    };
    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i > 0 && rest[i..].starts_with(" - CUDA_VISIBLE_DEVICES:")
}

fn is_deepspeed_info_chatter_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if bytes.len() < 36
        || bytes[0] != b'['
        || bytes[5] != b'-'
        || bytes[8] != b'-'
        || bytes[11] != b' '
        || bytes[14] != b':'
        || bytes[17] != b':'
        || !matches!(bytes[20], b',' | b'.')
    {
        return false;
    }
    if !(bytes[1..5].iter().all(u8::is_ascii_digit)
        && bytes[6..8].iter().all(u8::is_ascii_digit)
        && bytes[9..11].iter().all(u8::is_ascii_digit)
        && bytes[12..14].iter().all(u8::is_ascii_digit)
        && bytes[15..17].iter().all(u8::is_ascii_digit)
        && bytes[18..20].iter().all(u8::is_ascii_digit))
    {
        return false;
    }
    let mut i = 21;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 21 || !bytes[i..].starts_with(b"] [INFO] [") {
        return false;
    }
    i += 10;

    let file_start = i;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() && !matches!(bytes[i], b':' | b']') {
        i += 1;
    }
    if i < file_start + 4
        || i >= bytes.len()
        || bytes[i] != b':'
        || !trimmed[file_start..i].ends_with(".py")
    {
        return false;
    }
    i += 1;

    let line_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == line_start || i >= bytes.len() || bytes[i] != b':' {
        return false;
    }
    i += 1;

    let ident_start = i;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'<' | b'>'))
    {
        i += 1;
    }
    if i == ident_start || i >= bytes.len() || bytes[i] != b']' {
        return false;
    }

    !contains_deepspeed_vllm_excluded_keyword(bytes)
}

fn is_vllm_info_chatter_line(trimmed: &str) -> bool {
    let rest = if trimmed.starts_with('(') {
        let Some(close_pos) = trimmed.find(')') else {
            return false;
        };
        let tag = &trimmed[1..close_pos];
        if close_pos > 96 || !tag.contains("pid=") || tag.contains(['[', ']']) {
            return false;
        }
        trimmed[close_pos + 1..].trim_start_matches(' ')
    } else {
        trimmed
    };

    let Some(after_info) = rest.strip_prefix("INFO ") else {
        return false;
    };
    let after_info = after_info.trim_start_matches(' ');
    let bytes = after_info.as_bytes();
    if bytes.len() < 21
        || bytes[2] != b'-'
        || bytes[5] != b' '
        || bytes[8] != b':'
        || bytes[11] != b':'
        || bytes[14] != b' '
    {
        return false;
    }
    if !(bytes[0..2].iter().all(u8::is_ascii_digit)
        && bytes[3..5].iter().all(u8::is_ascii_digit)
        && bytes[6..8].iter().all(u8::is_ascii_digit)
        && bytes[9..11].iter().all(u8::is_ascii_digit)
        && bytes[12..14].iter().all(u8::is_ascii_digit))
    {
        return false;
    }

    let mut i = 15;
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'[' {
        i += 1;
    }

    let file_start = i;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() && !matches!(bytes[i], b':' | b']') {
        i += 1;
    }
    if i < file_start + 4
        || i >= bytes.len()
        || bytes[i] != b':'
        || !after_info[file_start..i].ends_with(".py")
    {
        return false;
    }
    i += 1;

    let line_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == line_start || i >= bytes.len() || bytes[i] != b']' {
        return false;
    }

    !contains_deepspeed_vllm_excluded_keyword(trimmed.as_bytes())
}

fn is_torch_cpp_info_line(trimmed: &str) -> bool {
    if is_benign_torch_cpp_info_line(trimmed) {
        return true;
    }
    let Some((level, file_name, payload)) = parse_torch_cpp_log_header(trimmed) else {
        return false;
    };
    if level != b'W' {
        return false;
    }
    let is_socket_cpp = file_name == "socket.cpp" || file_name.ends_with("/socket.cpp");
    if !is_socket_cpp || !payload.starts_with("[c10d] ") {
        return false;
    }
    let payload_bytes = payload.as_bytes();
    !contains_ascii_ci(payload_bytes, b"fatal")
        && !contains_ascii_ci(payload_bytes, b"watchdog")
        && !contains_ascii_ci(payload_bytes, b"timeout")
        && !contains_ascii_ci(payload_bytes, b"exception")
        && !contains_ascii_ci(payload_bytes, b"traceback")
        && !contains_alnum_word_ci(payload_bytes, b"oom")
        && !contains_alnum_word_ci(payload_bytes, b"nan")
        && !contains_alnum_word_ci(payload_bytes, b"inf")
}

fn is_hf_logger_info_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if !bytes.starts_with(b"[INFO|") {
        return false;
    }
    let mut i = 6;
    let file_start = i;
    while i < bytes.len()
        && !bytes[i].is_ascii_whitespace()
        && !matches!(bytes[i], b':' | b']' | b'[')
    {
        i += 1;
    }
    if i == file_start || i >= bytes.len() || bytes[i] != b':' {
        return false;
    }
    i += 1;
    let line_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == line_start || i >= bytes.len() || bytes[i] != b']' {
        return false;
    }
    let after_bracket = &trimmed[i + 1..];
    let Some((_, payload)) = after_bracket.split_once(" >> ") else {
        return false;
    };
    !contains_hf_logger_excluded_payload(payload.as_bytes())
}

fn contains_hf_logger_excluded_payload(payload: &[u8]) -> bool {
    contains_ascii_ci(payload, b"error")
        || contains_ascii_ci(payload, b"warn")
        || contains_ascii_ci(payload, b"fatal")
        || contains_ascii_ci(payload, b"exception")
        || contains_ascii_ci(payload, b"traceback")
        || contains_ascii_ci(payload, b"failed")
        || contains_alnum_word_ci(payload, b"oom")
        || contains_alnum_word_ci(payload, b"nan")
        || contains_alnum_word_ci(payload, b"inf")
        || contains_ascii_ci(payload, b"'loss'")
        || contains_ascii_ci(payload, b"\"loss\"")
        || contains_ascii_ci(payload, b"loss=")
        || contains_ascii_ci(payload, b"loss:")
        || contains_ascii_ci(payload, b"'eval_")
        || contains_ascii_ci(payload, b"\"eval_")
        || contains_ascii_ci(payload, b"eval_loss")
        || contains_ascii_ci(payload, b"val_loss")
        || contains_ascii_ci(payload, b"accuracy")
        || contains_ascii_ci(payload, b"acc=")
        || contains_ascii_ci(payload, b"acc:")
        || contains_ascii_ci(payload, b"f1=")
        || contains_ascii_ci(payload, b"f1:")
        || contains_ascii_ci(payload, b"perplexity")
        || contains_ascii_ci(payload, b"bleu")
        || contains_ascii_ci(payload, b"rouge")
        || contains_ascii_ci(payload, b"learning_rate")
}

fn contains_deepspeed_vllm_excluded_keyword(bytes: &[u8]) -> bool {
    contains_ascii_ci(bytes, b"error")
        || contains_ascii_ci(bytes, b"warn")
        || contains_ascii_ci(bytes, b"fatal")
        || contains_ascii_ci(bytes, b"exception")
        || contains_ascii_ci(bytes, b"traceback")
        || contains_ascii_ci(bytes, b"failed")
        || contains_alnum_word_ci(bytes, b"oom")
        || contains_alnum_word_ci(bytes, b"nan")
        || contains_alnum_word_ci(bytes, b"inf")
        || contains_ascii_ci(bytes, b"loss=")
        || contains_ascii_ci(bytes, b"loss:")
        || contains_ascii_ci(bytes, b"acc=")
        || contains_ascii_ci(bytes, b"acc:")
        || contains_ascii_ci(bytes, b"f1=")
        || contains_ascii_ci(bytes, b"f1:")
        || contains_ascii_ci(bytes, b"perplexity")
        || contains_ascii_ci(bytes, b"throughput")
        || contains_ascii_ci(bytes, b"tok/s")
}

fn is_inductor_autotune_kernel_row(line: &str, trimmed: &str) -> bool {
    if !line.starts_with("  ") {
        return false;
    }
    let has_kernel_prefix = trimmed.starts_with("triton_")
        || trimmed.starts_with("cublas_")
        || trimmed.starts_with("aten_")
        || trimmed.starts_with("cutlass_")
        || trimmed.starts_with("extern_");
    has_kernel_prefix && trimmed.contains(" ms ") && trimmed.trim_end().ends_with('%')
}

fn is_nccl_info_chatter_line(trimmed: &str) -> bool {
    if !(trimmed.starts_with("NCCL INFO ") || trimmed.contains(" NCCL INFO ")) {
        return false;
    }
    let bytes = trimmed.as_bytes();
    !contains_ascii_ci(bytes, b"error")
        && !contains_ascii_ci(bytes, b"failed")
        && !contains_ascii_ci(bytes, b"timeout")
        && !contains_ascii_ci(bytes, b"fatal")
        && !contains_ascii_ci(bytes, b"warn")
}

fn is_xla_tf_info_chatter_line(trimmed: &str) -> bool {
    if !(is_tf_xla_timestamped_info_line(trimmed) || is_abseil_glog_info_line(trimmed)) {
        return false;
    }
    !contains_xla_tf_excluded_keyword(trimmed.as_bytes())
}

fn is_tf_xla_timestamped_info_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if bytes.len() < 26
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes[10] != b' '
        || bytes[13] != b':'
        || bytes[16] != b':'
        || bytes[19] != b'.'
    {
        return false;
    }
    if !(bytes[0..4].iter().all(u8::is_ascii_digit)
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && bytes[8..10].iter().all(u8::is_ascii_digit)
        && bytes[11..13].iter().all(u8::is_ascii_digit)
        && bytes[14..16].iter().all(u8::is_ascii_digit)
        && bytes[17..19].iter().all(u8::is_ascii_digit))
    {
        return false;
    }
    let mut i = 20;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 20 || !bytes[i..].starts_with(b": I ") {
        return false;
    }
    let after = &trimmed[i + 4..];
    after.starts_with("tensorflow/")
        || after.starts_with("external/local_xla/")
        || after.starts_with("external/xla/")
        || after.starts_with("third_party/tensorflow/")
}

fn is_abseil_glog_info_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if bytes.len() < 22
        || bytes[0] != b'I'
        || bytes[5] != b' '
        || bytes[8] != b':'
        || bytes[11] != b':'
        || bytes[14] != b'.'
    {
        return false;
    }
    if !(bytes[1..5].iter().all(u8::is_ascii_digit)
        && bytes[6..8].iter().all(u8::is_ascii_digit)
        && bytes[9..11].iter().all(u8::is_ascii_digit)
        && bytes[12..14].iter().all(u8::is_ascii_digit))
    {
        return false;
    }
    let mut i = 15;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 15 {
        return false;
    }
    let ws1_start = i;
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    if i == ws1_start {
        return false;
    }
    let pid_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == pid_start {
        return false;
    }
    let ws2_start = i;
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    if i == ws2_start {
        return false;
    }
    let file_start = i;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() && !matches!(bytes[i], b':' | b']') {
        i += 1;
    }
    if i == file_start || i >= bytes.len() || bytes[i] != b':' {
        return false;
    }
    i += 1;
    let line_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i > line_start && i < bytes.len() && bytes[i] == b']'
}

fn contains_xla_tf_excluded_keyword(bytes: &[u8]) -> bool {
    contains_build_error_keyword(bytes)
        || contains_ascii_ci(bytes, b"check failed")
        || contains_ascii_ci(bytes, b"exception")
        || contains_ascii_ci(bytes, b"traceback")
        || contains_ascii_ci(bytes, b"failed_precondition")
        || contains_ascii_ci(bytes, b"resource_exhausted")
        || contains_ascii_ci(bytes, b"loss=")
        || contains_ascii_ci(bytes, b"loss:")
        || contains_ascii_ci(bytes, b"acc=")
        || contains_ascii_ci(bytes, b"acc:")
        || contains_ascii_ci(bytes, b"f1=")
        || contains_ascii_ci(bytes, b"psnr")
}

const WANDB_BOILERPLATE_PREFIXES: &[&str] = &[
    "Currently logged in as:",
    "Tracking run with wandb version",
    "Run data is saved locally",
    "Run `wandb offline`",
    "Syncing run ",
    "View project at ",
    "View run at ",
    "Waiting for W&B process to finish",
    "Synced ",
    "Find logs at:",
    "⭐",
    "🚀",
    "Appending key for",
    "W&B syncing is set to",
    "Uploading data to wandb",
];

fn is_wandb_boilerplate_line(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("wandb: ") else {
        return false;
    };
    let bytes = trimmed.as_bytes();
    if contains_ascii_ci(bytes, b"error")
        || contains_ascii_ci(bytes, b"failed")
        || contains_ascii_ci(bytes, b"fatal")
        || contains_ascii_ci(bytes, b"warning")
    {
        return false;
    }
    let body = rest.trim_start();
    WANDB_BOILERPLATE_PREFIXES
        .iter()
        .any(|prefix| body.starts_with(prefix))
}

fn is_curl_progress_header_1(trimmed: &str) -> bool {
    trimmed.starts_with("% Total") && trimmed.contains("% Received") && trimmed.contains("% Xferd")
}

fn is_curl_progress_header_2(trimmed: &str) -> bool {
    trimmed.starts_with("Dload")
        && trimmed.contains("Upload")
        && trimmed.contains("Spent")
        && trimmed.contains("Speed")
}

fn is_curl_progress_row(trimmed: &str) -> bool {
    let mut fields = trimmed.split_ascii_whitespace();
    let Some(f0) = fields.next() else {
        return false;
    };
    if !is_curl_pct_token(f0) {
        return false;
    }
    let Some(f1) = fields.next() else {
        return false;
    };
    if !is_curl_size_token(f1) {
        return false;
    }
    let Some(f2) = fields.next() else {
        return false;
    };
    if !is_curl_pct_token(f2) {
        return false;
    }
    for _ in 3..=7 {
        let Some(tok) = fields.next() else {
            return false;
        };
        if !is_curl_size_token(tok) {
            return false;
        }
    }
    for _ in 8..=10 {
        let Some(tok) = fields.next() else {
            return false;
        };
        if !is_curl_time_token(tok) {
            return false;
        }
    }
    let Some(f11) = fields.next() else {
        return false;
    };
    is_curl_size_token(f11) && fields.next().is_none()
}

fn is_curl_pct_token(tok: &str) -> bool {
    if tok == "--" {
        return true;
    }
    let bytes = tok.as_bytes();
    if bytes.is_empty() || bytes.len() > 3 || !bytes.iter().all(u8::is_ascii_digit) {
        return false;
    }
    tok.parse::<u16>().is_ok_and(|v| v <= 100)
}

fn is_curl_size_token(tok: &str) -> bool {
    if tok == "--" {
        return true;
    }
    let bytes = tok.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let num_end = if matches!(
        bytes[bytes.len() - 1],
        b'k' | b'K' | b'M' | b'G' | b'T' | b'P'
    ) {
        bytes.len() - 1
    } else {
        bytes.len()
    };
    if num_end == 0 {
        return false;
    }
    let mut seen_dot = false;
    let mut digits_before_dot = 0usize;
    let mut digits_after_dot = 0usize;
    for &b in &bytes[..num_end] {
        if b.is_ascii_digit() {
            if seen_dot {
                digits_after_dot += 1;
            } else {
                digits_before_dot += 1;
            }
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            return false;
        }
    }
    digits_before_dot > 0 && (!seen_dot || digits_after_dot > 0)
}

fn is_curl_time_token(tok: &str) -> bool {
    if tok == "--:--:--" {
        return true;
    }
    let bytes = tok.as_bytes();
    if bytes.len() >= 2
        && bytes[bytes.len() - 1] == b'd'
        && bytes[..bytes.len() - 1].iter().all(u8::is_ascii_digit)
    {
        return true;
    }
    if let Some((hours_part, mins_part)) = tok.split_once("h:")
        && !hours_part.is_empty()
        && hours_part.bytes().all(|b| b.is_ascii_digit())
        && let Some(mins) = mins_part.strip_suffix('m')
        && mins.len() == 2
        && mins.bytes().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    let mut parts = tok.split(':');
    let (Some(h), Some(m), Some(s), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    !h.is_empty()
        && h.bytes().all(|b| b.is_ascii_digit())
        && m.len() == 2
        && m.bytes().all(|b| b.is_ascii_digit())
        && s.len() == 2
        && s.bytes().all(|b| b.is_ascii_digit())
}

const HF_DOWNLOAD_EXTENSIONS: &[&str] = &[
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".gguf",
    ".json",
    ".txt",
    ".model",
    ".tiktoken",
    ".parquet",
    ".arrow",
    ".h5",
    ".hdf5",
    ".npz",
    ".npy",
    ".pkl",
    ".tar",
    ".gz",
    ".tgz",
    ".xz",
    ".bz2",
    ".zip",
    ".zst",
    ".whl",
    ".msgpack",
    ".spm",
];

fn is_hf_file_download_progress_line(trimmed: &str) -> bool {
    if !trimmed.contains("%|") {
        return false;
    }
    let Some((filename, bar_rest)) = trimmed.split_once(':') else {
        return false;
    };
    if filename.is_empty() || filename.bytes().any(|b| b.is_ascii_whitespace()) {
        return false;
    }
    if !bar_rest
        .as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_whitespace() || b.is_ascii_digit())
    {
        return false;
    }
    if bar_rest.contains('=') {
        return false;
    }
    let Some(pct_bar_idx) = bar_rest.find("%|") else {
        return false;
    };
    if !bar_rest[pct_bar_idx + 2..].contains('|') {
        return false;
    }
    let filename_bytes = filename.as_bytes();
    HF_DOWNLOAD_EXTENSIONS.iter().any(|ext| {
        filename_bytes.len() > ext.len() && ends_with_ascii_ci(filename_bytes, ext.as_bytes())
    })
}

fn is_tar_extract_line(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("x ") else {
        return false;
    };
    let path = rest.trim_end();
    !path.is_empty() && path.contains('/') && !path.bytes().any(|b| b.is_ascii_whitespace())
}

fn is_wget_dot_progress_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i + 1 >= bytes.len() {
        return false;
    }
    matches!(bytes[i], b'K' | b'M' | b'G')
        && matches!(bytes[i + 1], b' ' | b'\t')
        && trimmed[i + 2..].contains("..........")
}

fn is_cmake_configure_chatter_line(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("-- ") else {
        return false;
    };
    let bytes = trimmed.as_bytes();
    if contains_build_error_keyword(bytes)
        || contains_ascii_ci(bytes, b"notfound")
        || contains_ascii_ci(bytes, b"not found")
    {
        return false;
    }
    let trimmed_end = trimmed.trim_end();
    if ends_with_ascii_ci(trimmed_end.as_bytes(), b" - failed")
        || ends_with_ascii_ci(trimmed_end.as_bytes(), b" - not found")
    {
        return false;
    }
    (rest.starts_with("The ") && contains_ascii_ci(rest.as_bytes(), b"compiler identification"))
        || rest.starts_with("Detecting ")
        || rest.starts_with("Check for ")
        || rest.starts_with("Found ")
        || rest.starts_with("Looking for ")
        || rest.starts_with("Performing Test ")
}

fn ends_with_ascii_ci(haystack: &[u8], suffix_lower: &[u8]) -> bool {
    haystack.len() >= suffix_lower.len()
        && haystack[haystack.len() - suffix_lower.len()..].eq_ignore_ascii_case(suffix_lower)
}

fn is_uv_install_package_line(trimmed: &str) -> bool {
    let Some(rest) = trimmed
        .strip_prefix("+ ")
        .or_else(|| trimmed.strip_prefix("- "))
    else {
        return false;
    };
    let spec = rest.trim_end();
    let Some((pkg, ver)) = spec.split_once("==") else {
        return false;
    };
    if pkg.is_empty()
        || ver.is_empty()
        || spec.bytes().any(|b| b.is_ascii_whitespace())
        || ver.contains("==")
    {
        return false;
    }
    pkg.as_bytes()[0].is_ascii_alphanumeric()
        && pkg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && ver.as_bytes()[0].is_ascii_digit()
        && ver
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+' | b'!'))
}

fn is_cloud_shard_sync_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if contains_build_error_keyword(bytes)
        || contains_alnum_word_ci(bytes, b"error")
        || contains_ascii_ci(bytes, b"denied")
        || contains_ascii_ci(bytes, b"timeout")
    {
        return false;
    }
    (trimmed.starts_with("download: s3://") && trimmed.contains(" to "))
        || (trimmed.starts_with("upload: ") && trimmed.contains(" to s3://"))
        || trimmed.starts_with("Copying gs://")
}

fn is_mamba_txn_row_line(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix("+ ") else {
        return false;
    };
    let bytes = trimmed.as_bytes();
    if contains_build_error_keyword(bytes)
        || contains_alnum_word_ci(bytes, b"error")
        || contains_ascii_ci(bytes, b"conflict")
    {
        return false;
    }

    let mut count = 0usize;
    let mut first = "";
    let mut second = "";
    let mut prev = "";
    let mut last = "";

    for field in rest.split_ascii_whitespace() {
        if count == 0 {
            if !is_mamba_pkg_token(field) {
                return false;
            }
            first = field;
        } else if count == 1 {
            if !is_mamba_version_token(field) {
                return false;
            }
            second = field;
        } else if !is_mamba_table_field_token(field) {
            return false;
        }
        prev = last;
        last = field;
        count += 1;
    }

    if count < 4 || first.is_empty() || second.is_empty() {
        return false;
    }

    (is_mamba_numeric(prev) && is_mamba_size_unit(last)) || is_mamba_joined_size(last)
}

fn is_mamba_pkg_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    !bytes.is_empty()
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn is_mamba_version_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    !bytes.is_empty()
        && bytes[0].is_ascii_alphanumeric()
        && bytes.iter().any(u8::is_ascii_digit)
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'))
}

fn is_mamba_table_field_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    !bytes.is_empty()
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/' | b'+'))
}

fn is_mamba_numeric(token: &str) -> bool {
    let bytes = token.as_bytes();
    if bytes.is_empty() || bytes.len() > 12 {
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

fn is_mamba_size_unit(token: &str) -> bool {
    token.eq_ignore_ascii_case("b")
        || token.eq_ignore_ascii_case("kb")
        || token.eq_ignore_ascii_case("mb")
        || token.eq_ignore_ascii_case("gb")
        || token.eq_ignore_ascii_case("tb")
        || token.eq_ignore_ascii_case("kib")
        || token.eq_ignore_ascii_case("mib")
        || token.eq_ignore_ascii_case("gib")
        || token.eq_ignore_ascii_case("tib")
}

fn is_mamba_joined_size(token: &str) -> bool {
    let bytes = token.as_bytes();
    let mut split = 0usize;
    while split < bytes.len() && (bytes[split].is_ascii_digit() || bytes[split] == b'.') {
        split += 1;
    }
    split > 0
        && split < bytes.len()
        && is_mamba_numeric(&token[..split])
        && is_mamba_size_unit(&token[split..])
}

fn is_pytest_passing_line(trimmed: &str) -> bool {
    let trimmed_end = trimmed.trim_end();
    if !trimmed_end.contains("::") {
        return false;
    }
    let is_passed = trimmed_end.ends_with(" PASSED") || trimmed_end.contains(" PASSED [");
    is_passed && !trimmed_end.contains("FAILED") && !trimmed_end.contains("ERROR")
}

fn contains_error_or_failed(bytes: &[u8]) -> bool {
    contains_ascii_ci(bytes, b"error:") || contains_ascii_ci(bytes, b"failed")
}

fn contains_build_error_keyword(bytes: &[u8]) -> bool {
    contains_error_or_failed(bytes) || contains_ascii_ci(bytes, b"fatal")
}

fn contains_docker_build_error_keyword(bytes: &[u8]) -> bool {
    contains_build_error_keyword(bytes)
        || contains_ascii_ci(bytes, b"traceback")
        || contains_ascii_ci(bytes, b"exception:")
}

fn is_conda_progress_line(trimmed: &str) -> bool {
    let line = trimmed.trim_end();
    if !line.ends_with('%') || !line.contains(" | ") {
        return false;
    }
    let mut seg_count = 0usize;
    let mut has_bar_seg = false;
    let mut last_seg = "";
    for raw_seg in line.split('|') {
        let seg = raw_seg.trim();
        if seg_count > 0 && is_conda_progress_bar_segment(seg) {
            has_bar_seg = true;
        }
        last_seg = seg;
        seg_count += 1;
    }
    if seg_count < 3 || !has_bar_seg {
        return false;
    }
    let pct_body = last_seg.strip_suffix('%').map(str::trim).unwrap_or("");
    !pct_body.is_empty() && pct_body.bytes().all(|b| b.is_ascii_digit() || b == b'.')
}

fn is_conda_progress_bar_segment(seg: &str) -> bool {
    if seg.is_empty() {
        return false;
    }
    let has_bar_run =
        seg.contains("###") || seg.contains("━━━") || seg.contains("===") || seg.contains("███");
    if !has_bar_run {
        return false;
    }
    seg.chars().all(|ch| {
        matches!(
            ch,
            ' ' | '#' | '=' | '-' | '>' | '_' | '.' | '[' | ']' | '\u{2500}'..='\u{259F}'
        )
    })
}

fn is_docker_layer_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b'0'..=b'9' | b'a'..=b'f') {
        i += 1;
    }
    if i < 8 || i + 2 > bytes.len() || &bytes[i..i + 2] != b": " {
        return false;
    }
    let status = &trimmed[i + 2..];
    const DOCKER_LAYER_STATUSES: &[&str] = &[
        "Pulling fs layer",
        "Waiting",
        "Downloading",
        "Verifying Checksum",
        "Download complete",
        "Extracting",
        "Pull complete",
        "Already exists",
        "Pushing",
        "Pushed",
    ];
    DOCKER_LAYER_STATUSES.iter().any(|&prefix| {
        status
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.is_empty() || rest.as_bytes()[0].is_ascii_whitespace())
    })
}

fn is_docker_buildkit_step_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    if bytes.len() < 7 || bytes[0] != b'#' {
        return false;
    }
    let mut i = 1;
    let step_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == step_start || i >= bytes.len() || bytes[i] != b' ' {
        return false;
    }
    i += 1;
    let sec_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == sec_start || i >= bytes.len() || bytes[i] != b'.' {
        return false;
    }
    i += 1;
    let frac_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i > frac_start && i < bytes.len() && bytes[i] == b' ' && !trimmed[i + 1..].trim().is_empty()
}

fn is_apt_get_line(bytes: &[u8]) -> bool {
    if !bytes.starts_with(b"Get:") {
        return false;
    }
    let mut i = 4;
    let digits_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits_start {
        return false;
    }
    let ws_start = i;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i == ws_start {
        return false;
    }
    bytes[i..].starts_with(b"http")
}

fn is_prefixed_build_step(trimmed: &str) -> bool {
    let Some(rest) = strip_build_progress_prefix(trimmed) else {
        return false;
    };
    rest.starts_with("Building ")
        || rest.starts_with("Linking ")
        || rest.starts_with("Scanning dependencies of target ")
}

fn strip_build_progress_prefix(trimmed: &str) -> Option<&str> {
    let bytes = trimmed.as_bytes();
    let len = bytes.len();
    if len < 5 || bytes[0] != b'[' {
        return None;
    }
    let mut i = 1;
    while i < len && bytes[i] == b' ' {
        i += 1;
    }
    let first_digits_start = i;
    while i < len && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == first_digits_start || i >= len {
        return None;
    }
    match bytes[i] {
        b'%' => {
            i += 1;
        }
        b'/' => {
            i += 1;
            while i < len && bytes[i] == b' ' {
                i += 1;
            }
            let second_digits_start = i;
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == second_digits_start {
                return None;
            }
        }
        _ => return None,
    }
    if i + 1 >= len || bytes[i] != b']' || bytes[i + 1] != b' ' {
        return None;
    }
    i += 2;
    while i < len && bytes[i] == b' ' {
        i += 1;
    }
    Some(&trimmed[i..])
}

fn is_bare_build_object_step(trimmed: &str) -> bool {
    trimmed.starts_with("Building CXX object ")
        || trimmed.starts_with("Building CUDA object ")
        || trimmed.starts_with("Building C object ")
}

fn is_bare_link_step(trimmed: &str) -> bool {
    trimmed.starts_with("Linking CXX ")
        || trimmed.starts_with("Linking CUDA ")
        || trimmed.starts_with("Linking C ")
}

fn contains_cargo_version_tag(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i + 2 < bytes.len() {
        if bytes[i] == b' ' && bytes[i + 1] == b'v' && bytes[i + 2].is_ascii_digit() {
            return true;
        }
        i += 1;
    }
    false
}

fn is_git_progress_line(trimmed: &str) -> bool {
    let rest = trimmed
        .strip_prefix("Receiving objects:")
        .or_else(|| trimmed.strip_prefix("Resolving deltas:"))
        .or_else(|| trimmed.strip_prefix("Compressing objects:"))
        .or_else(|| trimmed.strip_prefix("Counting objects:"))
        .or_else(|| trimmed.strip_prefix("Updating files:"));
    let Some(after_colon) = rest else {
        return false;
    };
    let bytes = after_colon.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    let digits_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i > digits_start
        && i + 2 < bytes.len()
        && bytes[i] == b'%'
        && bytes[i + 1] == b' '
        && bytes[i + 2] == b'('
}

fn is_third_party_warning_line(line: &str) -> bool {
    if !line.contains("Warning:") {
        return false;
    }
    let has_warning_kind = line.contains(": UserWarning:")
        || line.contains(": FutureWarning:")
        || line.contains(": DeprecationWarning:")
        || line.contains(": PendingDeprecationWarning:")
        || line.contains(": RuntimeWarning:");
    if !has_warning_kind {
        return false;
    }
    line.contains("site-packages/")
        || line.contains("site-packages\\")
        || line.contains("dist-packages/")
        || line.contains("dist-packages\\")
        || line.contains("/lib/python")
        || line.contains("\\Lib\\")
}

fn find_progress_bar_close(bytes: &[u8], start: usize) -> Option<usize> {
    let len = bytes.len();
    let mut j = start;
    let mut char_count = 0usize;
    let mut has_bar_glyph = false;

    while j < len {
        let b = bytes[j];
        if b == b'|' {
            return (has_bar_glyph || char_count >= 3).then_some(j);
        }
        if b == b' ' {
            char_count += 1;
            j += 1;
        } else if matches!(b, b'=' | b'#' | b'-' | b'>' | b'_' | b'.') {
            has_bar_glyph = true;
            char_count += 1;
            j += 1;
        } else if b == 0xE2 && is_utf8_progress_bar_at(bytes, j) {
            has_bar_glyph = true;
            char_count += 1;
            j += 3;
        } else {
            return None;
        }
    }

    None
}

fn normalize_space_before_pct_bar(out: &mut String) {
    if !out.ends_with("<N>") {
        return;
    }
    let n_start = out.len() - 3;
    let bytes = out.as_bytes();
    let mut ws_start = n_start;
    while ws_start > 0 && bytes[ws_start - 1] == b' ' {
        ws_start -= 1;
    }
    let ws_count = n_start - ws_start;
    if ws_start == 0 && ws_count > 0 {
        out.clear();
        out.push_str("<N>");
    } else if ws_start > 0 && ws_count > 1 {
        out.truncate(ws_start + 1);
        out.push_str("<N>");
    }
}

fn normalize_space_before_inline_bar(out: &mut String) {
    let bytes = out.as_bytes();
    let len = bytes.len();
    let mut ws_start = len;
    while ws_start > 0 && bytes[ws_start - 1] == b' ' {
        ws_start -= 1;
    }
    let trailing_ws = len - ws_start;
    if ws_start > 0 && trailing_ws > 1 {
        out.truncate(ws_start + 1);
    }

    let suffix = if out.ends_with("<N>/<N> ") {
        "<N>/<N> "
    } else if out.ends_with("<N> ") {
        "<N> "
    } else {
        return;
    };
    let token_start = out.len() - suffix.len();
    let mut pre_ws_start = token_start;
    let updated = out.as_bytes();
    while pre_ws_start > 0 && updated[pre_ws_start - 1] == b' ' {
        pre_ws_start -= 1;
    }
    let pre_ws_count = token_start - pre_ws_start;
    if pre_ws_start == 0 && pre_ws_count > 0 {
        out.clear();
        out.push_str(suffix);
    } else if pre_ws_start > 0 && pre_ws_count > 1 {
        out.truncate(pre_ws_start + 1);
        out.push_str(suffix);
    }
}

#[inline]
fn is_utf8_progress_bar_at(bytes: &[u8], idx: usize) -> bool {
    if idx + 2 >= bytes.len() || bytes[idx] != 0xE2 {
        return false;
    }
    let b1 = bytes[idx + 1];
    let b2 = bytes[idx + 2];
    (b1 == 0x94 && matches!(b2, 0x80 | 0x81))
        || (b1 == 0x95 && matches!(b2, 0xB8 | 0xBA))
        || (b1 == 0x96 && (0x80..=0x9F).contains(&b2))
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

#[cfg(test)]
mod tests {
    use super::line_template_into;

    #[test]
    fn normalizes_variable_width_progress_bar_interiors_to_identical_template() {
        let mut t1 = String::new();
        let mut t2 = String::new();
        let mut t3 = String::new();
        let mut t4 = String::new();
        let mut t5 = String::new();

        line_template_into(
            "Fetching 12 files:   5%|█                   | 1/12 [00:02<00:48, 1.42it/s]",
            &mut t1,
        );
        line_template_into(
            "Fetching 12 files:  35%|███████             | 4/12 [00:17<00:33, 1.42it/s]",
            &mut t2,
        );
        line_template_into(
            "Fetching 12 files:  95%|███████████████████ | 11/12 [00:47<00:03, 1.42it/s]",
            &mut t3,
        );
        line_template_into(
            "Fetching 12 files: 100%|████████████████████| 12/12 [00:50<00:00, 1.42it/s]",
            &mut t4,
        );
        line_template_into(
            "Fetching 12 files:   0%|                    | 0/12 [00:00<00:50, 1.42it/s]",
            &mut t5,
        );

        assert_eq!(
            t1,
            "Fetching <N> files: <N>%|<B>| <N>/<N> [<N>:<N><<N>:<N>, <N>it/s]"
        );
        assert_eq!(t1, t2);
        assert_eq!(t1, t3);
        assert_eq!(t1, t4);
        assert_eq!(t1, t5);

        let mut bare_low = String::new();
        let mut bare_high = String::new();
        line_template_into("  5%|=>        | 5/100", &mut bare_low);
        line_template_into("100%|##########| 100/100", &mut bare_high);
        assert_eq!(bare_low, "<N>%|<B>| <N>/<N>");
        assert_eq!(bare_low, bare_high);
    }

    #[test]
    fn buckets_setup_and_third_party_warning_boilerplate_without_touching_user_warnings() {
        let mut tmpl = String::new();

        line_template_into(
            "Requirement already satisfied: torch>=2.2 in /opt/conda/lib/python3.11/site-packages (2.2.1)",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<PIP_SATISFIED>");

        line_template_into("Collecting transformers==4.40.0", &mut tmpl);
        assert_eq!(tmpl, "<PKG_DOWNLOAD>");

        line_template_into(
            "  Downloading transformers-4.40.0-py3-none-any.whl (9.0 MB)",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<PKG_DOWNLOAD>");

        line_template_into(
            "  Using cached numpy-1.26.4-cp311-manylinux_2_17_x86_64.whl (18.3 MB)",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<PKG_DOWNLOAD>");

        line_template_into(
            "Collecting flash-attn failed during wheel resolution",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<PKG_DOWNLOAD>");

        line_template_into(
            "/opt/conda/lib/python3.11/site-packages/transformers/models/mod_0.py:200: FutureWarning: deprecated flag",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<LIB_WARNING>");

        line_template_into(
            "C:\\venv\\Lib\\site-packages\\pydantic\\config.py:12: UserWarning: config changed",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<LIB_WARNING>");

        line_template_into(
            "/usr/local/lib/python3.10/dist-packages/timm/layers.py:48: DeprecationWarning: old api",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<LIB_WARNING>");

        line_template_into(
            "  warnings.warn(\"legacy_flag_0 is deprecated\", FutureWarning)",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<LIB_WARNING_CALL>");

        line_template_into(
            "/workspace/train.py:42: UserWarning: user checkpoint path is empty",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<LIB_WARNING>");
    }

    #[test]
    fn buckets_apt_cmake_ninja_cargo_extract_and_git_chatter_without_touching_errors() {
        let mut tmpl = String::new();

        line_template_into(
            "Selecting previously unselected package libssl3:amd64.",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<APT_SELECT>");

        line_template_into(
            "Preparing to unpack .../libssl3_3.0.2-0ubuntu1_amd64.deb ...",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<APT_UNPACK>");

        line_template_into("Unpacking libssl3:amd64 (3.0.2-0ubuntu1) ...", &mut tmpl);
        assert_eq!(tmpl, "<APT_UNPACK>");

        line_template_into("Setting up libssl3:amd64 (3.0.2-0ubuntu1) ...", &mut tmpl);
        assert_eq!(tmpl, "<APT_SETUP>");

        line_template_into(
            "Get:12 https://archive.ubuntu.com/ubuntu jammy/main amd64 libssl3 [1900 kB]",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<APT_GET>");

        line_template_into("Get: http://archive.ubuntu.com/ubuntu", &mut tmpl);
        assert_ne!(tmpl, "<APT_GET>");

        line_template_into(
            "[  3%] Building CXX object csrc/CMakeFiles/ext.dir/flash_fwd_hdim32.cu.o",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<BUILD_STEP>");

        line_template_into(
            "[14/50] Building CUDA object csrc/CMakeFiles/ext.dir/rotary.cu.o",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<BUILD_STEP>");

        line_template_into(
            "[ 1/ 50] Building C object csrc/CMakeFiles/ext.dir/helper.c.o",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<BUILD_STEP>");

        line_template_into(
            "[100%] Linking CXX shared library libflash_attn.so",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<BUILD_STEP>");

        line_template_into(
            "[ 5%] Scanning dependencies of target flash_attn",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<BUILD_STEP>");

        line_template_into("Scanning dependencies of target flash_attn", &mut tmpl);
        assert_eq!(tmpl, "<BUILD_STEP>");

        line_template_into("Building CXX object csrc/rotary.cu.o", &mut tmpl);
        assert_eq!(tmpl, "<BUILD_STEP>");

        line_template_into("Linking CXX shared library libext.so", &mut tmpl);
        assert_eq!(tmpl, "<BUILD_STEP>");

        line_template_into("Building model architecture from checkpoint", &mut tmpl);
        assert_ne!(tmpl, "<BUILD_STEP>");

        line_template_into(
            "[ 12%] Building CXX object csrc/rotary.cu.o: error: unknown type",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<BUILD_STEP>");

        line_template_into(
            "[ 12%] Building CXX object csrc/rotary.cu.o FAILED",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<BUILD_STEP>");

        line_template_into(
            "[ 12%] Building CXX object csrc/rotary.cu.o: fatal: header missing",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<BUILD_STEP>");

        line_template_into("   Compiling serde v1.0.219", &mut tmpl);
        assert_eq!(tmpl, "<CARGO_BUILD>");

        line_template_into("    Checking tokio v1.40.0 (/workspace/tokio)", &mut tmpl);
        assert_eq!(tmpl, "<CARGO_BUILD>");

        line_template_into("  Downloaded proc-macro2 v1.0.89", &mut tmpl);
        assert_eq!(tmpl, "<CARGO_BUILD>");

        line_template_into("Compiling shader graph for inference", &mut tmpl);
        assert_ne!(tmpl, "<CARGO_BUILD>");

        line_template_into("Compiling serde v1.0.219 failed", &mut tmpl);
        assert_ne!(tmpl, "<CARGO_BUILD>");

        line_template_into(
            "Extracting pytorch-2.3.1-py3.11_cuda12.1.conda: 100%",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<EXTRACT_PKG>");

        line_template_into("Extracting archive failed: unexpected EOF", &mut tmpl);
        assert_ne!(tmpl, "<EXTRACT_PKG>");

        line_template_into(
            "Receiving objects:  10% (100/1000), 4.00 MiB | 14.20 MiB/s",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<GIT_PROGRESS>");

        line_template_into("Resolving deltas: 100% (500/500)", &mut tmpl);
        assert_eq!(tmpl, "<GIT_PROGRESS>");

        line_template_into("E: Unable to locate package libfoo-dev", &mut tmpl);
        assert_eq!(tmpl, "E: Unable to locate package libfoo-dev");

        line_template_into("step=1 loss=2.1", &mut tmpl);
        assert_eq!(tmpl, "step=<N> loss=<N>");
    }

    #[test]
    fn buckets_uv_wheel_pytest_and_cargo_test_pass_chatter_without_folding_failures_or_diffs() {
        let mut tmpl = String::new();

        line_template_into(" + torch==2.4.0", &mut tmpl);
        assert_eq!(tmpl, "<UV_INSTALL>");

        line_template_into(" + hydra-core==1.3.2", &mut tmpl);
        assert_eq!(tmpl, "<UV_INSTALL>");

        line_template_into(" - numpy==1.26.4", &mut tmpl);
        assert_eq!(tmpl, "<UV_INSTALL>");

        line_template_into(" + torch==2.4.0+cu121", &mut tmpl);
        assert_eq!(tmpl, "<UV_INSTALL>");

        line_template_into("+ return x + 1", &mut tmpl);
        assert_ne!(tmpl, "<UV_INSTALL>");

        line_template_into("- assert a == b", &mut tmpl);
        assert_ne!(tmpl, "<UV_INSTALL>");

        line_template_into("+ a==b", &mut tmpl);
        assert_ne!(tmpl, "<UV_INSTALL>");

        line_template_into(
            "  Building wheel for flash-attn (pyproject.toml): started",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<PIP_WHEEL>");

        line_template_into(
            "  Building wheel for flash-attn (pyproject.toml): finished with status 'done'",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<PIP_WHEEL>");

        line_template_into(
            "  Created wheel for flash-attn: filename=flash_attn-1.0.0.whl size=42012",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<PIP_WHEEL>");

        line_template_into(
            "  Stored in directory: /root/.cache/pip/wheels/ab/cd/ef/flash-attn",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<PIP_WHEEL>");

        line_template_into(
            "  Building wheel for flash-attn (pyproject.toml): finished with status 'error'",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<PIP_WHEEL>");

        line_template_into(
            "tests/test_attention.py::test_flash_forward PASSED [  3%]",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<TEST_PASS>");

        line_template_into("tests/test_error_paths.py::test_ok PASSED", &mut tmpl);
        assert_eq!(tmpl, "<TEST_PASS>");

        line_template_into(
            "test attention::tests::flash_kernel_parity ... ok",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<TEST_PASS>");

        line_template_into(
            "FAILED tests/test_rope.py::test_rotary_emb - assert 0.42 == 0.85",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<TEST_PASS>");

        line_template_into(
            "ERROR tests/test_rope.py::test_rotary_emb PASSED [ 50%]",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<TEST_PASS>");

        line_template_into("E       assert 0.42 == 0.85", &mut tmpl);
        assert_ne!(tmpl, "<TEST_PASS>");

        line_template_into(
            "test attention::tests::flash_kernel_parity ... FAILED",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<TEST_PASS>");
    }

    #[test]
    fn buckets_conda_docker_layer_and_buildkit_chatter_without_folding_errors() {
        let mut tmpl = String::new();

        line_template_into(
            "pytorch-2.3.1        | 1.42 GB   | ############################# | 100%",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<CONDA_PKG>");

        line_template_into(
            "numpy-1.26.4         | 6.8 MB    | ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ | 100%",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<CONDA_PKG>");

        line_template_into(
            "scipy-1.14.0         | 38.2 MB   | ============================= |  85%",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<CONDA_PKG>");

        line_template_into(
            "pytorch-2.3.1        | 1.42 GB   | ###### | failed: checksum error 100%",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<CONDA_PKG>");

        for layer_line in [
            "a2abf6c4d29d: Pulling fs layer",
            "c7a4e4382001: Waiting",
            "4044b9ba67c9: Downloading [=====>          ]  5.12MB/52.4MB",
            "4044b9ba67c9: Verifying Checksum",
            "4044b9ba67c9: Download complete",
            "a2abf6c4d29d: Extracting [========>        ]  12.4MB/52.4MB",
            "a2abf6c4d29d: Pull complete",
            "e9afc4f90ab0: Already exists",
            "f1b5933fe4b5: Pushing [=============>      ]  18.2MB/42.1MB",
            "f1b5933fe4b5: Pushed",
        ] {
            line_template_into(layer_line, &mut tmpl);
            assert_eq!(
                tmpl, "<DOCKER_LAYER>",
                "expected layer fold for {layer_line}"
            );
        }

        line_template_into("abc1234: Waiting", &mut tmpl);
        assert_ne!(tmpl, "<DOCKER_LAYER>");

        line_template_into("DEADBEEF01: Waiting", &mut tmpl);
        assert_ne!(tmpl, "<DOCKER_LAYER>");

        line_template_into(
            "a2abf6c4d29d: Pulling fs layer failed with error: EOF",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<DOCKER_LAYER>");

        line_template_into(
            "#12 0.400 copying build/lib/flash_attn/ops.py -> build/lib/flash_attn",
            &mut tmpl,
        );
        assert_eq!(tmpl, "<DOCKER_BUILD_STEP>");

        line_template_into("#8 14.235 byte-compiling /usr/local/lib/mod.py", &mut tmpl);
        assert_eq!(tmpl, "<DOCKER_BUILD_STEP>");

        line_template_into(
            "#12 4.120 csrc/flash_attn.cu:42:10: error: undefined identifier",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<DOCKER_BUILD_STEP>");

        line_template_into("#12 4.120 Traceback (most recent call last):", &mut tmpl);
        assert_ne!(tmpl, "<DOCKER_BUILD_STEP>");

        line_template_into("#12 4.120 command failed with exit code 1", &mut tmpl);
        assert_ne!(tmpl, "<DOCKER_BUILD_STEP>");

        line_template_into(
            "ERROR: failed to solve: process \"/bin/sh -c pip install flash-attn\" did not complete successfully: exit code: 1",
            &mut tmpl,
        );
        assert_ne!(tmpl, "<DOCKER_BUILD_STEP>");
    }

    #[test]
    fn buckets_cmake_configure_chatter_without_folding_errors_or_missing_checks() {
        let mut tmpl = String::new();

        for chatter in [
            "-- The C compiler identification is GNU 11.4.0",
            "-- The CXX compiler identification is GNU 11.4.0",
            "-- The CUDA compiler identification is NVIDIA 12.1.105",
            "-- Detecting C compiler ABI info",
            "-- Detecting C compiler ABI info - done",
            "-- Check for working C compiler: /usr/bin/cc - skipped",
            "-- Found Python3: /usr/bin/python3 (found version \"3.11.8\")",
            "-- Looking for pthread.h",
            "-- Looking for pthread.h - found",
            "-- Performing Test CMAKE_HAVE_LIBC_PTHREAD",
            "-- Performing Test CMAKE_HAVE_LIBC_PTHREAD - Success",
        ] {
            line_template_into(chatter, &mut tmpl);
            assert_eq!(
                tmpl, "<CMAKE_CONFIGURE>",
                "expected CMake configure fold for: {chatter}"
            );
        }

        for preserved in [
            "-- Performing Test HAS_AVX512 - Failed",
            "-- Performing Test HAS_FP8 - FAILED",
            "-- Looking for sys/types.h - not found",
            "-- Looking for nccl.h - Not Found",
            "-- Found NCCL: NCCL_LIBRARY-NOTFOUND",
            "-- Could NOT find NCCL (missing: NCCL_LIBRARIES NCCL_INCLUDE_DIRS)",
            "CMake Error at CMakeLists.txt:94 (find_package):",
            "-- The project version is 1.2.3",
            "-- Found CUDA: error: driver mismatch",
        ] {
            line_template_into(preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<CMAKE_CONFIGURE>",
                "must NOT fold CMake diagnostic/non-chatter line: {preserved}"
            );
        }
    }

    #[test]
    fn buckets_unzip_tar_and_wget_dataset_unpack_chatter_without_folding_errors() {
        let mut tmpl = String::new();

        for unpack_line in [
            "  inflating: dataset/train/img_0001.jpg",
            " extracting: dataset/labels/train.json",
            "x dataset/val/shard_001.parquet",
            "x dataset/val/shard_002.parquet  ",
        ] {
            line_template_into(unpack_line, &mut tmpl);
            assert_eq!(
                tmpl, "<EXTRACT_PKG>",
                "expected extract fold for: {unpack_line}"
            );
        }

        for wget_line in [
            "     0K .......... .......... .......... .......... ..........  5% 12.4M 8s",
            "    50K .......... .......... .......... .......... .......... 10% 14.1M 7s",
            "   120M\t..........\t50% 42.1M 2s",
            "     1G .......... .......... .......... .......... .......... 99% 50.0M 0s",
        ] {
            line_template_into(wget_line, &mut tmpl);
            assert_eq!(
                tmpl, "<PKG_DOWNLOAD>",
                "expected wget download fold for: {wget_line}"
            );
        }

        for preserved in [
            "  inflating: dataset/bad.zip error: invalid compressed data",
            " extracting: dataset/bad.zip failed",
            "x single_file_without_slash.txt",
            "x a/b extra token",
            "x dataset/bad.tar fatal: corrupt",
            "50K ... 5%",
            "50K .......... failed",
            "tar: Error is not recoverable: exiting now",
        ] {
            line_template_into(preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<EXTRACT_PKG>",
                "must NOT fold extract error/non-matching line: {preserved}"
            );
            assert_ne!(
                tmpl, "<PKG_DOWNLOAD>",
                "must NOT fold download error/non-matching line: {preserved}"
            );
        }
    }

    #[test]
    fn buckets_hf_file_tqdm_and_curl_progress_tables_without_folding_errors_or_training_bars() {
        let mut tmpl = String::new();

        for download_line in [
            "config.json:  45%|████▌     | 2.24G/4.98G [00:12<00:15, 182MB/s]",
            "model-00001-of-00006.safetensors: 100%|██████████| 4.98G/4.98G [00:27<00:00, 184MB/s]",
            "MODEL_WEIGHTS.SAFETENSORS:100%|██████████| 4.98G/4.98G [00:27<00:00, 184MB/s]",
            "tokenizer.model:  80%|████████  | 400k/500k [00:01<00:00, 320kB/s]",
            "shard_00.parquet:  10%|█         | 10M/100M [00:01<00:09, 10MB/s]",
            "archive.tar.gz:  50%|█████     | 50M/100M [00:05<00:05, 10MB/s]",
            "  % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current",
            "                                 Dload  Upload   Total   Spent    Left  Speed",
            "  0     0    0     0    0     0      0      0 --:--:-- --:--:-- --:--:--     0",
            "  4 4521M   4  3600k    0     0   940k      0  0:00:54  0:00:02  0:00:52   940k",
            "100 4521M 100  4500M    0     0  82.4M      0  0:00:54  0:00:50  0:00:04  82.4M",
            " --  123M  --   123M    0     0  12.3M      0       5d  12h:30m --:--:--  12.3M",
        ] {
            line_template_into(download_line, &mut tmpl);
            assert_eq!(
                tmpl, "<PKG_DOWNLOAD>",
                "expected <PKG_DOWNLOAD> fold for: {download_line}"
            );
        }

        for preserved in [
            "curl: (22) The requested URL returned error: 404",
            "curl: (6) Could not resolve host: datasets.example.invalid",
            "Epoch 4: 100%|██████████| 250/250 [00:42<00:00,  5.92it/s, v_num=0, train_loss=0.312, val_acc=0.924]",
            "eval.json: 100%|██████████| 100/100 [00:02<00:00, val_acc=0.92]",
            "config.json: 100%|██████████| 1.0K/1.0K [00:00<00:00] error: checksum mismatch",
            ".json: 100%|██████████| 1.0K/1.0K [00:00<00:00]",
            "101 4521M 100 4500M 0 0 82.4M 0 0:00:54 0:00:50 0:00:04 82.4M",
            "100 4521M 100 4500M 0 0 82.4M 0 0:00:54 0:00:50 0:00:04",
            "100 4521M 100 4500M 0 0 82.4M 0 0:00:54 0:00:50 0:00:04 82.4M extra",
            "1 2 3 4 5 6 7 8 9 10 11 12",
            "Fetching 12 files:   5%|█                   | 1/12 [00:02<00:48, 1.42it/s]",
        ] {
            line_template_into(preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<PKG_DOWNLOAD>",
                "must NOT fold preserved/non-matching line: {preserved}"
            );
        }
    }

    #[test]
    fn buckets_nccl_xla_tf_and_wandb_startup_chatter_without_folding_alerts_or_metrics() {
        let mut tmpl = String::new();

        for nccl_line in [
            "gpu01:12345:12345 [0] NCCL INFO Bootstrap : Using eth0:10.0.0.1<0>",
            "NCCL INFO Using network IB",
            "gpu01:12345:12345 [4] NCCL INFO comm 0x55a1 rank 0 nranks 8 cudaDev 0 busId 10000 - Init COMPLETE",
        ] {
            line_template_into(nccl_line, &mut tmpl);
            assert_eq!(tmpl, "<NCCL_INFO>", "expected <NCCL_INFO> for: {nccl_line}");
        }

        for nccl_preserved in [
            "gpu01:12345:12345 [0] NCCL WARN Cuda failure 'out of memory'",
            "gpu01:12345:12345 [0] NCCL ERROR remote process exited",
            "gpu01:12345:12345 [0] NCCL INFO timeout waiting for peer",
            "gpu01:12345:12345 [0] NCCL INFO init failed",
            "gpu01:12345:12345 [0] NCCL INFO error code 3",
            "gpu01:12345:12345 [0] NCCL INFO warn threshold exceeded",
        ] {
            line_template_into(nccl_preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<NCCL_INFO>",
                "must NOT fold NCCL alert line: {nccl_preserved}"
            );
        }

        for xla_line in [
            "2026-04-12 14:22:11.101234: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on.",
            "2026-04-12 14:22:11.201111: I external/local_xla/xla/stream_executor/cuda/cuda_executor.cc:901] NUMA node -1",
            "2026-04-12 14:22:11.201111: I external/xla/xla/service/service.cc:168] XLA initialized",
            "2026-04-12 14:22:11.201111: I third_party/tensorflow/core/common.cc:42] ready",
            "I0412 14:22:11.400000 12345 pjrt_client.cc:112] TfrtGpuClient created with 8 devices",
            "I0412 14:22:11.410000 12345 xla_bridge.py:867] Unable to initialize backend 'rocm': NOT_FOUND",
        ] {
            line_template_into(xla_line, &mut tmpl);
            assert_eq!(
                tmpl, "<XLA_TF_INFO>",
                "expected <XLA_TF_INFO> for: {xla_line}"
            );
        }

        for xla_preserved in [
            "2026-04-12 14:22:11.101234: E tensorflow/core/util/port.cc:153] fatal op mismatch",
            "2026-04-12 14:22:11.101234: W tensorflow/core/util/port.cc:153] memory pressure",
            "2026-04-12 14:22:11.101234: F tensorflow/core/util/port.cc:153] Check failed: x > 0",
            "F0101 12:00:00.000000 12345 pjrt_client.cc:412] Check failed: device_count > 0",
            "E0412 14:22:11.400000 12345 allocator.cc:210] RESOURCE_EXHAUSTED: OOM",
            "W0412 14:22:11.400000 12345 xla_bridge.py:100] fallback mode",
            "I0412 14:22:11.400000 12345 train.py:88] step=10 loss=0.412 acc=0.91",
            "I0412 14:22:11.400000 12345 eval.py:90] psnr 29.4 dB",
            "I0412 14:22:11.400000 12345 op.cc:42] Check failed: ok",
            "I0412 14:22:11.400000 12345 op.cc:42] RESOURCE_EXHAUSTED: OOM",
        ] {
            line_template_into(xla_preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<XLA_TF_INFO>",
                "must NOT fold XLA/TF alert or metric line: {xla_preserved}"
            );
        }

        for wandb_line in [
            "wandb: Currently logged in as: researcher (ml-lab).",
            "wandb: Tracking run with wandb version 0.17.5",
            "wandb: Run data is saved locally in /workspace/wandb/run-abc",
            "wandb: Run `wandb offline` to turn off syncing.",
            "wandb: Syncing run exp-llama3-lora-seed42",
            "wandb: View project at https://wandb.ai/ml-lab/paper-repro",
            "wandb: View run at https://wandb.ai/ml-lab/paper-repro/runs/abc123",
            "wandb: Waiting for W&B process to finish... (success).",
            "wandb: Synced 5 W&B file(s)",
            "wandb: Find logs at: ./wandb/run-abc/logs",
            "wandb: ⭐️ View project at https://wandb.ai/ml-lab/paper-repro",
            "wandb: 🚀 View run at https://wandb.ai/ml-lab/paper-repro/runs/abc123",
            "wandb: Appending key for api.wandb.ai to your netrc file",
            "wandb: W&B syncing is set to `offline` in this directory.",
            "wandb: Uploading data to wandb",
        ] {
            line_template_into(wandb_line, &mut tmpl);
            assert_eq!(
                tmpl, "<WANDB_BOILERPLATE>",
                "expected <WANDB_BOILERPLATE> for: {wandb_line}"
            );
        }

        for wandb_preserved in [
            "wandb: Run summary:",
            "wandb: val/acc 0.9185",
            "wandb: ERROR Unable to authenticate",
            "wandb: WARNING Network timeout",
            "wandb: Synced 0 files failed with error",
        ] {
            line_template_into(wandb_preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<WANDB_BOILERPLATE>",
                "must NOT fold wandb summary/metric/alert line: {wandb_preserved}"
            );
        }

        for ds_line in [
            "[2026-12-31 07:10:00,123] [INFO] [config.py:1004:print]   activation_checkpointing_config ..................... {enabled: False}",
            "[2026-12-31 07:10:01.456] [INFO] [logging.py:96:log_dist] [Rank 0] DeepSpeed info: version=0.14.4",
            "[2026-12-31 07:10:02,789] [INFO] [engine.py:210:<module>] Initializing DeepSpeed ZeRO stage 3",
        ] {
            line_template_into(ds_line, &mut tmpl);
            assert_eq!(
                tmpl, "<DEEPSPEED_INFO>",
                "expected <DEEPSPEED_INFO> for: {ds_line}"
            );
        }

        for ds_preserved in [
            "[2026-12-31 07:10:00,123] [WARNING] [config.py:1004:print] deprecated option",
            "[2026-12-31 07:10:00,123] [INFO] [train.py:42:step] step=10 loss=0.412 acc=0.91",
            "[2026-12-31 07:10:00,123] [INFO] [eval.py:88:run] f1=0.88 perplexity=12.4",
            "[2026-12-31 07:10:00,123] [INFO] [worker.py:12:run] CUDA OOM while allocating buffer",
            "[2026-12-31 07:10:00,123] [INFO] [worker.py:12:run] grad norm is NaN",
            "[2026-12-31 07:10:00,123] [INFO] [worker.py:12:run] loss is inf",
            "[2026-12-31 07:10:00,123] [INFO] [worker.py:12:run] error loading checkpoint",
        ] {
            line_template_into(ds_preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<DEEPSPEED_INFO>",
                "must NOT fold DeepSpeed alert or metric line: {ds_preserved}"
            );
        }

        for vllm_line in [
            "INFO 12-31 07:10:01 llm_engine.py:237] Initializing an LLM engine (v0.6.3) with config: model=meta-llama/Llama-3.1-8B",
            "INFO 12-31 07:10:02 selector.py:135] Using Flash Attention backend.",
            "INFO 12-31 07:10:03 [cache_engine.py:52] # GPU blocks: 4096, # CPU blocks: 512",
            "(EngineCore_0 pid=18492) INFO 12-31 07:10:05 model_runner.py:1072] Loading model weights took 14.9595 GB",
            "(RayWorkerWrapper pid=18493) INFO 12-31 07:10:06 worker.py:241] Memory profiling takes 1.23 seconds",
        ] {
            line_template_into(vllm_line, &mut tmpl);
            assert_eq!(tmpl, "<VLLM_INFO>", "expected <VLLM_INFO> for: {vllm_line}");
        }

        for ray_line in [
            "2026-12-31 07:40:01,123\tINFO worker.py:1749 -- Started a local Ray instance. View the dashboard at 127.0.0.1:8265",
            "2026-12-31 07:40:01 INFO worker.py:1749 -- Connecting to existing Ray cluster",
            "(RayWorkerWrapper pid=18493) INFO Initializing worker process on node 0",
            "(TrainActor pid=22101, ip=10.0.0.2) INFO Synchronized shard table",
        ] {
            line_template_into(ray_line, &mut tmpl);
            assert_eq!(tmpl, "<RAY_INFO>", "expected <RAY_INFO> for: {ray_line}");
        }

        for ray_preserved in [
            "(RayWorkerWrapper pid=12303) WARNING 12-31 07:40:05 worker.py:310] Slow interconnect on rank 2",
            "2026-12-31 07:40:01,123\tERROR worker.py:1749 -- Worker crashed",
            "2026-12-31 07:40:01,123\tINFO worker.py:1749 -- step=10 loss=0.412",
            "(RayWorkerWrapper pid=12303) INFO 12-31 07:40:05 worker.py:310] OOM during cache init",
        ] {
            line_template_into(ray_preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<RAY_INFO>",
                "must NOT fold Ray alert or metric line: {ray_preserved}"
            );
        }

        for pl_line in [
            "GPU available: True (cuda), used: True",
            "TPU available: False, using: 0 TPU cores",
            "HPU available: False, using: 0 HPUs",
            "MPS available: False, using: 0 MPS devices",
            "Initializing distributed: GLOBAL_RANK: 0, MEMBER: 1/8",
            "LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0,1,2,3,4,5,6,7]",
        ] {
            line_template_into(pl_line, &mut tmpl);
            assert_eq!(
                tmpl, "<LIGHTNING_INIT>",
                "expected <LIGHTNING_INIT> for: {pl_line}"
            );
        }

        for pl_preserved in [
            "GPU available: False, WARNING: falling back to CPU",
            "LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0] ERROR: failed to bind",
            "Initializing distributed: GLOBAL_RANK: 0 failed with timeout",
        ] {
            line_template_into(pl_preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<LIGHTNING_INIT>",
                "must NOT fold Lightning alert line: {pl_preserved}"
            );
        }

        for vllm_preserved in [
            "WARNING 12-31 07:10:11 worker.py:402] KV cache utilization high",
            "ERROR 12-31 07:10:11 worker.py:402] failed to allocate cache",
            "INFO 12-31 07:10:06 bench.py:88] Output token throughput (tok/s): 412.8",
            "INFO 12-31 07:10:06 eval.py:42] loss=0.312 acc=0.91",
            "INFO 12-31 07:10:06 worker.py:88] OOM detected during prefill",
            "INFO 12-31 07:10:06 worker.py:88] warning: low kv cache headroom",
        ] {
            line_template_into(vllm_preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<VLLM_INFO>",
                "must NOT fold vLLM alert or metric line: {vllm_preserved}"
            );
        }
    }

    #[test]
    fn normalizes_keras3_and_rich_unicode_progress_bars_and_nn_module_layers() {
        let mut t1 = String::new();
        let mut t2 = String::new();
        let mut t3 = String::new();
        let mut t4 = String::new();

        line_template_into(
            "50/1000 ━                   0s 10ms/step - accuracy: 0.8100 - loss: 0.4200",
            &mut t1,
        );
        line_template_into(
            "100/1000 ━━                  0s 10ms/step - accuracy: 0.8300 - loss: 0.3900",
            &mut t2,
        );
        line_template_into(
            "950/1000 ━━━━━━━━━━━━━━━━━━━ 10s 10ms/step - accuracy: 0.9080 - loss: 0.2500",
            &mut t3,
        );
        line_template_into(
            "  50/1000 ━─────────────────── 0s 10ms/step - accuracy: 0.8100 - loss: 0.4200",
            &mut t4,
        );

        assert_eq!(
            t1,
            "<N>/<N> <B> <N>s <N>ms/step - accuracy: <N> - loss: <N>"
        );
        assert_eq!(t1, t2);
        assert_eq!(t1, t3);
        assert_eq!(t1, t4);

        let mut r1 = String::new();
        let mut r2 = String::new();
        let mut r3 = String::new();
        line_template_into(
            "Training ━━━╸────────────────────────   6% 0:00:01",
            &mut r1,
        );
        line_template_into(
            "Training ━━━━━━━━━━━━━━━━━━╺━━━━━━━━━  60% 0:00:12",
            &mut r2,
        );
        line_template_into(
            "Training ━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:20",
            &mut r3,
        );
        assert_eq!(r1, "Training <B> <N> <N>:<N>:<N>");
        assert_eq!(r1, r2);
        assert_eq!(r1, r3);

        let mut dash = String::new();
        line_template_into("alpha ─ beta", &mut dash);
        assert_eq!(dash, "alpha ─ beta");

        let mut tmpl = String::new();
        for layer_line in [
            "  (model): LlamaModel(",
            "    (embed_tokens): Embedding(128256, 4096)",
            "      (0): LlamaDecoderLayer(",
            "      (0-3): LlamaDecoderLayer(",
            "      (0-3): 4 x LlamaDecoderLayer(",
            "          (q_proj): Linear(in_features=4096, out_features=4096, bias=False)",
            "          (act_fn): SiLU()",
            "        (input_layernorm): LlamaRMSNorm((4096,), eps=1e-05)",
        ] {
            line_template_into(layer_line, &mut tmpl);
            assert_eq!(
                tmpl, "<NN_MODULE_LAYER>",
                "expected <NN_MODULE_LAYER> for: {layer_line}"
            );
        }

        for preserved in [
            "LlamaForCausalLM(",
            "(model): LlamaModel(",
            "  (0): lowercase_fn(x)",
            "  )",
            "  (err): RuntimeError(failed)",
            "  (loss): Linear(nan)",
            "  (grad): Norm(inf)",
            "  (mem): Allocator(OOM)",
            "  (cfg): Module(warning: deprecated)",
            "  (exc): ValueException(bad shape)",
            "  (tb): Traceback(frame)",
            "  (fatal): FatalLayer(abort)",
        ] {
            line_template_into(preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<NN_MODULE_LAYER>",
                "must NOT fold non-module or error line: {preserved}"
            );
        }
    }

    #[test]
    fn buckets_hf_logger_info_chatter_without_folding_metrics_or_alerts() {
        let mut tmpl = String::new();
        for hf_line in [
            "[INFO|configuration_utils.py:728] 2026-12-31 09:10:01,123 >> loading configuration file config.json from cache at /root/.cache/hf/config.json",
            "[INFO|modeling_utils.py:3474] 2026-12-31 09:10:02,456 >> loading weights file model.safetensors.index.json from cache at /root/.cache/hf/idx.json",
            "[INFO|trainer.py:2134] 2026-12-31 09:10:05,244 >>   Gradient Accumulation steps = 8",
            "[INFO|trainer.py:2128] 2026-12-31 09:10:05,240 >> ***** Running training *****",
            "  [INFO|modeling_bloom.py:42] 2026-12-31 09:10:05,245 >> Instantiating BloomForCausalLM information config",
        ] {
            line_template_into(hf_line, &mut tmpl);
            assert_eq!(
                tmpl, "<HF_LOGGER_INFO>",
                "expected <HF_LOGGER_INFO> for: {hf_line}"
            );
        }

        for preserved in [
            "[WARNING|modeling_utils.py:4300] 2026-12-31 09:10:05,900 >> Some weights were not initialized",
            "[ERROR|trainer.py:100] 2026-12-31 09:10:05,901 >> training aborted",
            "[CRITICAL|trainer.py:101] 2026-12-31 09:10:05,902 >> unrecoverable state",
            "[INFO|trainer.py:2200] 2026-12-31 09:12:00,000 >> {'loss': 0.412, 'learning_rate': 5e-5, 'epoch': 1.0}",
            "[INFO|trainer.py:2201] 2026-12-31 09:12:01,000 >> {\"loss\": 0.391, \"eval_f1\": 0.91}",
            "[INFO|trainer.py:2202] 2026-12-31 09:12:02,000 >> step=50 loss=0.380 acc=0.92 f1=0.88",
            "[INFO|trainer.py:2203] 2026-12-31 09:12:03,000 >> eval_loss = 0.41 val_loss = 0.43",
            "[INFO|trainer.py:2204] 2026-12-31 09:12:04,000 >> perplexity 12.4 bleu 31.2 rouge 44.1 accuracy 0.91",
            "[INFO|trainer.py:2205] 2026-12-31 09:12:05,000 >> grad norm is NaN",
            "[INFO|trainer.py:2206] 2026-12-31 09:12:06,000 >> grad norm is inf",
            "[INFO|trainer.py:2207] 2026-12-31 09:12:07,000 >> CUDA OOM during backward",
            "[INFO|trainer.py:2208] 2026-12-31 09:12:08,000 >> error loading checkpoint shard",
            "[INFO|trainer.py:2209] 2026-12-31 09:12:09,000 >> checkpoint save failed",
            "[INFO|trainer.py:2210] 2026-12-31 09:12:10,000 >> warning: slow dataloader",
            "[INFO|trainer.py] 2026-12-31 09:12:11,000 >> missing line number",
            "[INFO|:12] 2026-12-31 09:12:12,000 >> missing filename",
            "[INFO|trainer.py:abc] 2026-12-31 09:12:13,000 >> non-numeric line number",
            "[INFO|trainer.py:12] 2026-12-31 09:12:14,000 missing arrow separator",
        ] {
            line_template_into(preserved, &mut tmpl);
            assert_ne!(
                tmpl, "<HF_LOGGER_INFO>",
                "must NOT fold HF alert/metric/malformed line: {preserved}"
            );
        }
    }
}
