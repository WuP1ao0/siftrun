use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};

use siftrun_core::{CoreError, sha256_hex, validate_relative_path};

const DEFAULT_MAX_DEPTH: usize = 8;
const DEFAULT_MAX_TOTAL_BYTES: usize = 8 * 1024 * 1024;
const DEFAULT_MAX_CLAIMS: usize = 256;
const DEFAULT_MAX_CONTEXT_BYTES: usize = 80;
const MAX_MULTICOLUMN_SPAN: usize = 32;
const MAX_HEADER_MERGE_ROWS: usize = 3;
const MAX_EXPANDED_FILES: usize = 4_096;
const PRECEDING_CONTEXT_SCAN_BYTES: usize = 1_024;
const SECTION_ID_HEX_LEN: usize = 12;

const LOWER_IS_BETTER_EXACT_TOKENS: &[&str] = &[
    "loss",
    "ppl",
    "perplexity",
    "fid",
    "wer",
    "cer",
    "mae",
    "mse",
    "rmse",
    "error",
    "err",
    "nll",
    "bpd",
];

const LOWER_IS_BETTER_SUBSTRINGS: &[&str] = &["loss", "perplexity", "error", "rmse"];

const HIGHER_IS_BETTER_EXACT_TOKENS: &[&str] = &[
    "acc",
    "accuracy",
    "f1",
    "bleu",
    "rouge",
    "map",
    "psnr",
    "ssim",
    "auc",
    "score",
    "precision",
    "recall",
    "iou",
    "miou",
];

const HIGHER_IS_BETTER_SUBSTRINGS: &[&str] = &[
    "accuracy",
    "bleu",
    "rouge",
    "psnr",
    "ssim",
    "score",
    "precision",
    "recall",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PaperParseLimits {
    pub max_depth: usize,
    pub max_total_bytes: usize,
    pub max_claims: usize,
    pub max_context_bytes: usize,
}

impl Default for PaperParseLimits {
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_DEPTH,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_claims: DEFAULT_MAX_CLAIMS,
            max_context_bytes: DEFAULT_MAX_CONTEXT_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParsedClaimGoal {
    Min,
    Max,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ParsedSection {
    pub section_id: String,
    pub level: u8,
    pub title: String,
    pub heading_path: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ParsedEquation {
    pub label: Option<String>,
    pub environment: String,
    pub latex: String,
    pub context: String,
    pub byte_start: usize,
    pub byte_end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ParsedTable {
    pub table_id: String,
    pub label: Option<String>,
    pub caption: Option<String>,
    pub headers: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub summary_text: String,
    pub byte_start: usize,
    pub byte_end: usize,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ParsedClaim {
    pub table_id: String,
    pub method_label: String,
    pub metric_name: String,
    pub goal: ParsedClaimGoal,
    pub value: f64,
    pub raw_cell: String,
    pub is_emphasis: bool,
    pub unit: Option<String>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ParsedPaper {
    pub sections: Vec<ParsedSection>,
    pub equations: Vec<ParsedEquation>,
    pub tables: Vec<ParsedTable>,
    pub claims: Vec<ParsedClaim>,
}

const fn is_even(value: usize) -> bool {
    (value & 1) == 0
}

const fn is_odd(value: usize) -> bool {
    (value & 1) == 1
}

fn count_preceding_backslashes(bytes: &[u8], pos: usize) -> usize {
    let mut count = 0usize;
    let mut idx = pos;
    while idx > 0 {
        idx -= 1;
        if bytes[idx] == b'\\' {
            count = count.saturating_add(1);
        } else {
            break;
        }
    }
    count
}

fn is_escaped_at(bytes: &[u8], pos: usize) -> bool {
    is_odd(count_preceding_backslashes(bytes, pos))
}

fn is_command_backslash_at(bytes: &[u8], pos: usize) -> bool {
    bytes.get(pos) == Some(&b'\\') && is_even(count_preceding_backslashes(bytes, pos))
}

fn ceil_char_boundary(input: &str, mut index: usize) -> usize {
    if index >= input.len() {
        return input.len();
    }
    while index < input.len() && !input.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn tail_utf8_bytes(input: &str, max_bytes: usize) -> String {
    if max_bytes == 0 || input.is_empty() {
        return String::new();
    }
    if input.len() <= max_bytes {
        return input.to_owned();
    }
    let start = ceil_char_boundary(input, input.len().saturating_sub(max_bytes));
    input[start..].trim_start().to_owned()
}

fn next_utf8_step(input: &str, pos: usize) -> usize {
    let bytes = input.as_bytes();
    match bytes.get(pos) {
        None => 0,
        Some(&byte) if byte < 0x80 => 1,
        Some(_) => input[pos..].chars().next().map_or(1, char::len_utf8),
    }
}

fn skip_ascii_whitespace(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\r' | b'\n') {
        pos += 1;
    }
    pos
}

fn read_ascii_alpha_command(input: &str, start: usize) -> (&str, usize) {
    let bytes = input.as_bytes();
    let mut end = start;
    while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
        end += 1;
    }
    (&input[start..end], end)
}

fn parse_balanced_braces(input: &str, open_pos: usize) -> Option<(&str, usize)> {
    let bytes = input.as_bytes();
    if bytes.get(open_pos) != Some(&b'{') {
        return None;
    }
    let mut depth = 1usize;
    let mut idx = open_pos + 1;
    while idx < bytes.len() {
        match bytes[idx] {
            b'{' if !is_escaped_at(bytes, idx) => {
                depth = depth.saturating_add(1);
                idx += 1;
            }
            b'}' if !is_escaped_at(bytes, idx) => {
                depth -= 1;
                if depth == 0 {
                    return Some((&input[open_pos + 1..idx], idx + 1));
                }
                idx += 1;
            }
            byte if byte < 0x80 => {
                idx += 1;
            }
            _ => {
                idx += next_utf8_step(input, idx);
            }
        }
    }
    None
}

fn parse_optional_brackets(input: &str, open_pos: usize) -> Option<(&str, usize)> {
    let bytes = input.as_bytes();
    if bytes.get(open_pos) != Some(&b'[') {
        return None;
    }
    let mut bracket_depth = 1usize;
    let mut brace_depth = 0usize;
    let mut idx = open_pos + 1;
    while idx < bytes.len() {
        match bytes[idx] {
            b'{' if !is_escaped_at(bytes, idx) => {
                brace_depth = brace_depth.saturating_add(1);
                idx += 1;
            }
            b'}' if !is_escaped_at(bytes, idx) => {
                brace_depth = brace_depth.saturating_sub(1);
                idx += 1;
            }
            b'[' if brace_depth == 0 && !is_escaped_at(bytes, idx) => {
                bracket_depth = bracket_depth.saturating_add(1);
                idx += 1;
            }
            b']' if brace_depth == 0 && !is_escaped_at(bytes, idx) => {
                bracket_depth -= 1;
                if bracket_depth == 0 {
                    return Some((&input[open_pos + 1..idx], idx + 1));
                }
                idx += 1;
            }
            byte if byte < 0x80 => {
                idx += 1;
            }
            _ => {
                idx += next_utf8_step(input, idx);
            }
        }
    }
    None
}

fn parse_optional_parens(input: &str, open_pos: usize) -> Option<(&str, usize)> {
    let bytes = input.as_bytes();
    if bytes.get(open_pos) != Some(&b'(') {
        return None;
    }
    let mut depth = 1usize;
    let mut idx = open_pos + 1;
    while idx < bytes.len() {
        match bytes[idx] {
            b'(' if !is_escaped_at(bytes, idx) => {
                depth = depth.saturating_add(1);
                idx += 1;
            }
            b')' if !is_escaped_at(bytes, idx) => {
                depth -= 1;
                if depth == 0 {
                    return Some((&input[open_pos + 1..idx], idx + 1));
                }
                idx += 1;
            }
            byte if byte < 0x80 => {
                idx += 1;
            }
            _ => {
                idx += next_utf8_step(input, idx);
            }
        }
    }
    None
}

pub fn strip_latex_comments(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    let mut consecutive_backslashes = 0usize;
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            consecutive_backslashes = consecutive_backslashes.saturating_add(1);
            output.push(ch);
            continue;
        }
        if ch == '%' && is_even(consecutive_backslashes) {
            consecutive_backslashes = 0;
            while let Some(&next_ch) = chars.peek() {
                if next_ch == '\n' {
                    break;
                }
                let _ = chars.next();
            }
            continue;
        }
        consecutive_backslashes = 0;
        output.push(ch);
    }
    output
}

fn mask_latex_comments_preserving_offsets(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut masked = Vec::with_capacity(bytes.len());
    let mut idx = 0usize;
    let mut consecutive_backslashes = 0usize;
    while idx < bytes.len() {
        let byte = bytes[idx];
        if byte == b'\\' {
            consecutive_backslashes = consecutive_backslashes.saturating_add(1);
            masked.push(byte);
            idx += 1;
            continue;
        }
        if byte == b'%' && is_even(consecutive_backslashes) {
            consecutive_backslashes = 0;
            while idx < bytes.len() && bytes[idx] != b'\n' {
                masked.push(b' ');
                idx += 1;
            }
            continue;
        }
        consecutive_backslashes = 0;
        if byte < 0x80 {
            masked.push(byte);
            idx += 1;
        } else {
            let step = next_utf8_step(input, idx);
            masked.extend_from_slice(&bytes[idx..idx + step]);
            idx += step;
        }
    }
    String::from_utf8(masked).unwrap_or_else(|_| input.to_owned())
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

fn validate_latex_rel_path(raw: &str) -> Result<String, CoreError> {
    if raw.chars().any(char::is_control) {
        return Err(CoreError::InvalidInput(
            "LaTeX path must not contain control characters".to_owned(),
        ));
    }
    let normalized = validate_relative_path(raw)?;
    if normalized == "." {
        return Err(CoreError::InvalidInput(
            "LaTeX path must refer to a relative file".to_owned(),
        ));
    }
    Ok(normalized)
}

fn has_tex_extension(rel_path: &str) -> bool {
    Path::new(rel_path)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("tex"))
}

enum ContainedFileProbe {
    File { path: PathBuf, canonical: PathBuf },
    NotFound,
    NotRegularFile,
}

fn probe_contained_file(
    root_dir: &Path,
    canon_root: &Path,
    normalized_rel: &str,
) -> Result<ContainedFileProbe, CoreError> {
    let segments: Vec<&str> = normalized_rel
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .collect();
    if segments.is_empty() {
        return Err(CoreError::InvalidInput(
            "LaTeX path must refer to a relative file".to_owned(),
        ));
    }
    let mut current = root_dir.to_path_buf();
    for (idx, segment) in segments.iter().enumerate() {
        current.push(segment);
        let meta = match std::fs::symlink_metadata(&current) {
            Ok(meta) => meta,
            Err(err) if err.kind() == ErrorKind::NotFound => {
                return Ok(ContainedFileProbe::NotFound);
            }
            Err(err) => {
                return Err(CoreError::StorageFailure(format!(
                    "failed to inspect LaTeX path {normalized_rel}: {err}"
                )));
            }
        };
        if is_symlink_or_reparse(&meta) {
            return Err(CoreError::PathTraversalDenied(format!(
                "symlink or reparse point is not permitted in LaTeX input: {normalized_rel}"
            )));
        }
        let is_last = idx + 1 == segments.len();
        if is_last {
            if !meta.file_type().is_file() {
                return Ok(ContainedFileProbe::NotRegularFile);
            }
        } else if !meta.file_type().is_dir() {
            return Ok(ContainedFileProbe::NotFound);
        }
    }
    let canon_file = current.canonicalize().map_err(|err| {
        CoreError::StorageFailure(format!(
            "failed to canonicalize LaTeX path {normalized_rel}: {err}"
        ))
    })?;
    if !canon_file.starts_with(canon_root) {
        return Err(CoreError::PathTraversalDenied(format!(
            "LaTeX path escapes root directory: {normalized_rel}"
        )));
    }
    Ok(ContainedFileProbe::File {
        path: current,
        canonical: canon_file,
    })
}

fn resolve_contained_tex_file(
    root_dir: &Path,
    canon_root: &Path,
    raw_rel: &str,
) -> Result<(PathBuf, PathBuf), CoreError> {
    let normalized = validate_latex_rel_path(raw_rel)?;
    let first_probe = probe_contained_file(root_dir, canon_root, &normalized)?;
    if let ContainedFileProbe::File { path, canonical } = first_probe {
        return Ok((path, canonical));
    }
    if !has_tex_extension(&normalized) {
        let with_tex = format!("{normalized}.tex");
        let validated_tex = validate_latex_rel_path(&with_tex)?;
        match probe_contained_file(root_dir, canon_root, &validated_tex)? {
            ContainedFileProbe::File { path, canonical } => return Ok((path, canonical)),
            ContainedFileProbe::NotRegularFile => {
                return Err(CoreError::InvalidInput(format!(
                    "LaTeX input target is not a regular file: {validated_tex}"
                )));
            }
            ContainedFileProbe::NotFound => {}
        }
    }
    match first_probe {
        ContainedFileProbe::NotRegularFile => Err(CoreError::InvalidInput(format!(
            "LaTeX input target is not a regular file: {normalized}"
        ))),
        ContainedFileProbe::NotFound | ContainedFileProbe::File { .. } => Err(CoreError::NotFound(
            format!("LaTeX input file not found: {normalized}"),
        )),
    }
}

fn read_file_bounded(path: &Path, remaining_budget: usize) -> Result<String, CoreError> {
    let file = File::open(path).map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            CoreError::NotFound(format!("LaTeX file not found: {err}"))
        } else {
            CoreError::StorageFailure(format!("failed to open LaTeX file: {err}"))
        }
    })?;
    let open_meta = file.metadata().map_err(|err| {
        CoreError::StorageFailure(format!("failed to read LaTeX file metadata: {err}"))
    })?;
    if !open_meta.file_type().is_file() {
        return Err(CoreError::InvalidInput(
            "LaTeX input target is not a regular file".to_owned(),
        ));
    }
    let read_limit = u64::try_from(remaining_budget)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut reader = file.take(read_limit);
    let mut bytes = Vec::new();
    reader
        .read_to_end(&mut bytes)
        .map_err(|err| CoreError::StorageFailure(format!("failed to read LaTeX file: {err}")))?;
    if bytes.len() > remaining_budget {
        return Err(CoreError::InvalidInput(
            "expanded LaTeX output exceeds max_total_bytes budget".to_owned(),
        ));
    }
    String::from_utf8(bytes)
        .map_err(|err| CoreError::InvalidInput(format!("LaTeX file is not valid UTF-8: {err}")))
}

fn push_bounded(output: &mut String, chunk: &str, max_total_bytes: usize) -> Result<(), CoreError> {
    let next_len = output.len().saturating_add(chunk.len());
    if next_len > max_total_bytes {
        return Err(CoreError::InvalidInput(format!(
            "expanded LaTeX output exceeds max_total_bytes limit ({max_total_bytes})"
        )));
    }
    output.push_str(chunk);
    Ok(())
}

struct ExpandContext<'a> {
    root_dir: &'a Path,
    canon_root: &'a Path,
    limits: &'a PaperParseLimits,
    active_stack: HashSet<PathBuf>,
    total_files_expanded: usize,
}

fn expand_file_recursive(
    ctx: &mut ExpandContext<'_>,
    raw_rel: &str,
    depth: usize,
    output: &mut String,
) -> Result<(), CoreError> {
    if depth > ctx.limits.max_depth {
        return Err(CoreError::InvalidInput(format!(
            "LaTeX input recursion depth exceeds max_depth ({})",
            ctx.limits.max_depth
        )));
    }
    if ctx.total_files_expanded >= MAX_EXPANDED_FILES {
        return Err(CoreError::InvalidInput(format!(
            "LaTeX input expansion count exceeds limit ({MAX_EXPANDED_FILES})"
        )));
    }
    let (file_path, canon_file) =
        resolve_contained_tex_file(ctx.root_dir, ctx.canon_root, raw_rel)?;
    if !ctx.active_stack.insert(canon_file.clone()) {
        return Err(CoreError::InvalidInput(
            "cyclic LaTeX input detected".to_owned(),
        ));
    }
    ctx.total_files_expanded = ctx.total_files_expanded.saturating_add(1);
    let result = expand_file_contents(ctx, &file_path, depth, output);
    ctx.active_stack.remove(&canon_file);
    result
}

fn expand_file_contents(
    ctx: &mut ExpandContext<'_>,
    file_path: &Path,
    depth: usize,
    output: &mut String,
) -> Result<(), CoreError> {
    let remaining = ctx.limits.max_total_bytes.saturating_sub(output.len());
    let raw_content = read_file_bounded(file_path, remaining)?;
    let stripped = strip_latex_comments(&raw_content);
    let bytes = stripped.as_bytes();
    let mut cursor = 0usize;
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' {
            let bs_count = count_preceding_backslashes(bytes, idx + 1);
            if is_odd(bs_count) {
                let (cmd, after_cmd) = read_ascii_alpha_command(&stripped, idx + 1);
                if matches!(cmd, "input" | "include") {
                    let arg_start = skip_ascii_whitespace(bytes, after_cmd);
                    if let Some((target_raw, after_arg)) =
                        parse_balanced_braces(&stripped, arg_start)
                    {
                        push_bounded(output, &stripped[cursor..idx], ctx.limits.max_total_bytes)?;
                        expand_file_recursive(ctx, target_raw.trim(), depth + 1, output)?;
                        cursor = after_arg;
                        idx = after_arg;
                        continue;
                    }
                }
            }
            idx += 1;
            continue;
        }
        idx += next_utf8_step(&stripped, idx);
    }
    push_bounded(output, &stripped[cursor..], ctx.limits.max_total_bytes)?;
    Ok(())
}

pub fn expand_latex_inputs(
    root_dir: &Path,
    entry_rel: &str,
    limits: &PaperParseLimits,
) -> Result<String, CoreError> {
    let canon_root = root_dir.canonicalize().map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            CoreError::NotFound(format!("LaTeX root directory not found: {err}"))
        } else {
            CoreError::StorageFailure(format!(
                "failed to canonicalize LaTeX root directory: {err}"
            ))
        }
    })?;
    if !canon_root.is_dir() {
        return Err(CoreError::InvalidInput(
            "LaTeX root path must be a directory".to_owned(),
        ));
    }
    let mut output = String::new();
    let mut ctx = ExpandContext {
        root_dir,
        canon_root: &canon_root,
        limits,
        active_stack: HashSet::new(),
        total_files_expanded: 0,
    };
    expand_file_recursive(&mut ctx, entry_rel, 0, &mut output)?;
    Ok(output)
}

fn collapse_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_ws = true;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn map_symbol_macro(cmd: &str) -> Option<&'static str> {
    match cmd {
        "pm" => Some("±"),
        "uparrow" => Some("↑"),
        "downarrow" => Some("↓"),
        "times" => Some("×"),
        "le" | "leq" => Some("≤"),
        "ge" | "geq" => Some("≥"),
        "approx" => Some("≈"),
        "sim" => Some("~"),
        "cdot" => Some("·"),
        "alpha" => Some("α"),
        "beta" => Some("β"),
        "gamma" => Some("γ"),
        "delta" => Some("δ"),
        "epsilon" | "varepsilon" => Some("ε"),
        "lambda" => Some("λ"),
        "mu" => Some("μ"),
        "sigma" => Some("σ"),
        "tau" => Some("τ"),
        "theta" => Some("θ"),
        "omega" => Some("ω"),
        "infty" => Some("∞"),
        "quad" | "qquad" | "enspace" | "thinspace" => Some(" "),
        _ => None,
    }
}

fn is_unwrap_one_arg_macro(cmd: &str) -> bool {
    matches!(
        cmd,
        "textbf"
            | "emph"
            | "textit"
            | "texttt"
            | "textrm"
            | "textsc"
            | "mathrm"
            | "mathbf"
            | "mathit"
            | "mathcal"
            | "mathsf"
            | "mathtt"
            | "text"
            | "textsf"
            | "textsl"
            | "textnormal"
            | "underline"
            | "operatorname"
            | "mbox"
            | "hbox"
            | "boldsymbol"
    )
}

fn is_drop_arg_macro(cmd: &str) -> bool {
    matches!(
        cmd,
        "label"
            | "cite"
            | "citep"
            | "citet"
            | "citealp"
            | "citealt"
            | "ref"
            | "eqref"
            | "pageref"
            | "autoref"
            | "cref"
            | "Cref"
            | "footnote"
            | "color"
            | "rowcolor"
            | "cellcolor"
            | "hspace"
            | "vspace"
            | "phantom"
            | "hphantom"
            | "vphantom"
    )
}

fn is_zero_arg_format_macro(cmd: &str) -> bool {
    matches!(
        cmd,
        "bf" | "bfseries"
            | "it"
            | "itshape"
            | "rm"
            | "rmfamily"
            | "tt"
            | "ttfamily"
            | "sc"
            | "scshape"
            | "small"
            | "footnotesize"
            | "scriptsize"
            | "tiny"
            | "normalsize"
            | "large"
            | "Large"
            | "centering"
            | "noindent"
            | "smallskip"
            | "medskip"
            | "bigskip"
    )
}

fn clean_latex_text(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut idx = 0usize;
    while idx < bytes.len() {
        match bytes[idx] {
            b'\\' => {
                let next_idx = idx + 1;
                let Some(&next_byte) = bytes.get(next_idx) else {
                    break;
                };
                if next_byte.is_ascii_alphabetic() {
                    let (cmd, after_cmd) = read_ascii_alpha_command(input, next_idx);
                    if cmd == "begin"
                        && let Some((env_name, after_begin)) = match_env_tag(input, idx, "begin")
                        && is_tabular_env(&env_name)
                    {
                        idx = skip_tabular_header_args(input, &env_name, after_begin)
                            .unwrap_or(after_begin);
                        continue;
                    }
                    if cmd == "end"
                        && let Some((env_name, after_end)) = match_env_tag(input, idx, "end")
                        && is_tabular_env(&env_name)
                    {
                        idx = after_end;
                        continue;
                    }
                    if is_unwrap_one_arg_macro(cmd) {
                        let arg_pos = skip_ascii_whitespace(bytes, after_cmd);
                        if bytes.get(arg_pos) == Some(&b'{') {
                            idx = arg_pos + 1;
                        } else {
                            idx = after_cmd;
                        }
                        continue;
                    }
                    if matches!(cmd, "textcolor" | "colorbox") {
                        let mut pos = skip_ascii_whitespace(bytes, after_cmd);
                        if let Some((_, next_pos)) = parse_optional_brackets(input, pos) {
                            pos = skip_ascii_whitespace(bytes, next_pos);
                        }
                        if let Some((_, after_first)) = parse_balanced_braces(input, pos) {
                            let second_pos = skip_ascii_whitespace(bytes, after_first);
                            if bytes.get(second_pos) == Some(&b'{') {
                                idx = second_pos + 1;
                            } else {
                                idx = second_pos;
                            }
                        } else {
                            idx = bytes.len();
                        }
                        continue;
                    }
                    if cmd == "multirow" {
                        let mut pos = skip_ascii_whitespace(bytes, after_cmd);
                        let Some((_, after_rows)) = parse_balanced_braces(input, pos) else {
                            idx = bytes.len();
                            continue;
                        };
                        pos = skip_ascii_whitespace(bytes, after_rows);
                        if let Some((_, after_opt1)) = parse_optional_brackets(input, pos) {
                            pos = skip_ascii_whitespace(bytes, after_opt1);
                        }
                        let Some((_, after_width)) = parse_balanced_braces(input, pos) else {
                            idx = bytes.len();
                            continue;
                        };
                        pos = skip_ascii_whitespace(bytes, after_width);
                        if let Some((_, after_opt2)) = parse_optional_brackets(input, pos) {
                            pos = skip_ascii_whitespace(bytes, after_opt2);
                        }
                        if bytes.get(pos) == Some(&b'{') {
                            idx = pos + 1;
                        } else {
                            idx = pos;
                        }
                        continue;
                    }
                    if is_drop_arg_macro(cmd) {
                        let mut pos = after_cmd;
                        if bytes.get(pos) == Some(&b'*') {
                            pos += 1;
                        }
                        pos = skip_ascii_whitespace(bytes, pos);
                        if bytes.get(pos) == Some(&b'[') {
                            if let Some((_, next_pos)) = parse_optional_brackets(input, pos) {
                                pos = skip_ascii_whitespace(bytes, next_pos);
                            } else {
                                idx = bytes.len();
                                continue;
                            }
                        }
                        if bytes.get(pos) == Some(&b'{') {
                            if let Some((_, next_pos)) = parse_balanced_braces(input, pos) {
                                idx = next_pos;
                            } else {
                                idx = bytes.len();
                            }
                        } else {
                            idx = pos;
                        }
                        continue;
                    }
                    if let Some(symbol) = map_symbol_macro(cmd) {
                        out.push_str(symbol);
                        idx = after_cmd;
                        continue;
                    }
                    if is_zero_arg_format_macro(cmd) {
                        idx = after_cmd;
                        continue;
                    }
                    out.push('\\');
                    out.push_str(cmd);
                    idx = after_cmd;
                    continue;
                }
                match next_byte {
                    b'%' | b'&' | b'_' | b'$' | b'#' | b'{' | b'}' => {
                        out.push(next_byte as char);
                        idx += 2;
                    }
                    b' ' | b',' | b';' | b':' | b'\\' => {
                        out.push(' ');
                        idx += 2;
                    }
                    b'!' => {
                        idx += 2;
                    }
                    byte if byte < 0x80 => {
                        out.push(byte as char);
                        idx += 2;
                    }
                    _ => {
                        let step = next_utf8_step(input, next_idx);
                        out.push_str(&input[next_idx..next_idx + step]);
                        idx = next_idx + step;
                    }
                }
            }
            b'{' | b'}' | b'$' => {
                idx += 1;
            }
            b'~' => {
                out.push(' ');
                idx += 1;
            }
            byte if byte < 0x80 => {
                out.push(byte as char);
                idx += 1;
            }
            _ => {
                let step = next_utf8_step(input, idx);
                out.push_str(&input[idx..idx + step]);
                idx += step;
            }
        }
    }
    collapse_whitespace(&out)
}

fn extract_first_label(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' {
            let bs_count = count_preceding_backslashes(bytes, idx + 1);
            if is_odd(bs_count) {
                let (cmd, after_cmd) = read_ascii_alpha_command(input, idx + 1);
                if cmd == "label" {
                    let arg_pos = skip_ascii_whitespace(bytes, after_cmd);
                    if let Some((raw_label, _)) = parse_balanced_braces(input, arg_pos) {
                        let trimmed = raw_label.trim();
                        if !trimmed.is_empty() {
                            return Some(trimmed.to_owned());
                        }
                    }
                }
            }
            idx += 1;
            continue;
        }
        idx += next_utf8_step(input, idx);
    }
    None
}

fn extract_first_caption(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' {
            let bs_count = count_preceding_backslashes(bytes, idx + 1);
            if is_odd(bs_count) {
                let (cmd, after_cmd) = read_ascii_alpha_command(input, idx + 1);
                if cmd == "caption" {
                    let mut pos = after_cmd;
                    if bytes.get(pos) == Some(&b'*') {
                        pos += 1;
                    }
                    pos = skip_ascii_whitespace(bytes, pos);
                    if let Some((_, after_opt)) = parse_optional_brackets(input, pos) {
                        pos = skip_ascii_whitespace(bytes, after_opt);
                    }
                    if let Some((raw_cap, _)) = parse_balanced_braces(input, pos) {
                        let cleaned = clean_latex_text(raw_cap);
                        if !cleaned.is_empty() {
                            return Some(cleaned);
                        }
                    }
                }
            }
            idx += 1;
            continue;
        }
        idx += next_utf8_step(input, idx);
    }
    None
}

fn section_level(cmd: &str) -> Option<u8> {
    match cmd {
        "section" => Some(1),
        "subsection" => Some(2),
        "subsubsection" => Some(3),
        _ => None,
    }
}

struct RawSectionHit {
    level: u8,
    cmd_start: usize,
    body_start: usize,
    title: String,
}

fn strip_trailing_end_document(text: &str) -> &str {
    let trimmed = text.trim_end();
    if let Some(prefix) = trimmed.strip_suffix("\\end{document}") {
        prefix.trim_end()
    } else {
        trimmed
    }
}

fn extract_sections(doc_id: &str, raw_tex: &str, masked: &str) -> Vec<ParsedSection> {
    let bytes = masked.as_bytes();
    let mut hits = Vec::new();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' {
            let bs_count = count_preceding_backslashes(bytes, idx + 1);
            if is_odd(bs_count) {
                let (cmd, after_cmd) = read_ascii_alpha_command(masked, idx + 1);
                if let Some(level) = section_level(cmd) {
                    let mut pos = after_cmd;
                    if bytes.get(pos) == Some(&b'*') {
                        pos += 1;
                    }
                    pos = skip_ascii_whitespace(bytes, pos);
                    if bytes.get(pos) == Some(&b'[') {
                        if let Some((_, after_opt)) = parse_optional_brackets(masked, pos) {
                            pos = skip_ascii_whitespace(bytes, after_opt);
                        } else {
                            idx = after_cmd;
                            continue;
                        }
                    }
                    if let Some((raw_title, after_title)) = parse_balanced_braces(masked, pos) {
                        let stripped_title = strip_latex_comments(raw_title);
                        let cleaned_title = clean_latex_text(&stripped_title);
                        hits.push(RawSectionHit {
                            level,
                            cmd_start: idx,
                            body_start: after_title,
                            title: cleaned_title,
                        });
                        idx = after_title;
                        continue;
                    }
                }
            }
            idx += 1;
            continue;
        }
        idx += next_utf8_step(masked, idx);
    }

    let mut stack: Vec<(u8, String)> = Vec::new();
    let mut sections = Vec::with_capacity(hits.len());
    for (hit_idx, hit) in hits.iter().enumerate() {
        while stack.last().is_some_and(|(lvl, _)| *lvl >= hit.level) {
            stack.pop();
        }
        stack.push((hit.level, hit.title.clone()));
        let heading_path = stack
            .iter()
            .map(|(_, title)| title.as_str())
            .collect::<Vec<_>>()
            .join(" > ");
        let digest = sha256_hex(format!("{doc_id}|{heading_path}").as_bytes());
        let section_id: String = digest.chars().take(SECTION_ID_HEX_LEN).collect();
        let mut byte_end = raw_tex.len();
        for next_hit in &hits[hit_idx + 1..] {
            if next_hit.level <= hit.level {
                byte_end = next_hit.cmd_start;
                break;
            }
        }
        let body_start = hit.body_start.min(byte_end);
        let stripped_body = strip_latex_comments(&raw_tex[body_start..byte_end]);
        let body_text = strip_trailing_end_document(&stripped_body)
            .trim()
            .to_owned();
        sections.push(ParsedSection {
            section_id,
            level: hit.level,
            title: hit.title.clone(),
            heading_path,
            byte_start: hit.cmd_start,
            byte_end,
            text: body_text,
        });
    }
    sections
}

fn is_equation_env(env: &str) -> bool {
    matches!(
        env,
        "equation"
            | "equation*"
            | "align"
            | "align*"
            | "gather"
            | "gather*"
            | "multline"
            | "multline*"
    )
}

fn match_env_tag(masked: &str, backslash_pos: usize, tag_cmd: &str) -> Option<(String, usize)> {
    let bytes = masked.as_bytes();
    let bs_count = count_preceding_backslashes(bytes, backslash_pos + 1);
    if !is_odd(bs_count) {
        return None;
    }
    let (cmd, after_cmd) = read_ascii_alpha_command(masked, backslash_pos + 1);
    if cmd != tag_cmd {
        return None;
    }
    let arg_pos = skip_ascii_whitespace(bytes, after_cmd);
    let (env_name, after_arg) = parse_balanced_braces(masked, arg_pos)?;
    Some((env_name.trim().to_owned(), after_arg))
}

fn find_matching_env_end(
    masked: &str,
    env_name: &str,
    search_start: usize,
) -> Option<(usize, usize)> {
    let bytes = masked.as_bytes();
    let mut depth = 1usize;
    let mut idx = search_start;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' {
            if let Some((found_begin, after_begin)) = match_env_tag(masked, idx, "begin") {
                if found_begin == env_name {
                    depth = depth.saturating_add(1);
                    idx = after_begin;
                    continue;
                }
            } else if let Some((found_end, after_end)) = match_env_tag(masked, idx, "end")
                && found_end == env_name
            {
                depth -= 1;
                if depth == 0 {
                    return Some((idx, after_end));
                }
                idx = after_end;
                continue;
            }
            idx += 1;
            continue;
        }
        idx += next_utf8_step(masked, idx);
    }
    None
}

fn find_display_math_end(masked: &str, search_start: usize) -> Option<(usize, usize)> {
    let bytes = masked.as_bytes();
    let mut idx = search_start;
    while idx + 1 < bytes.len() {
        if bytes[idx] == b'\\' && bytes[idx + 1] == b']' {
            let bs_count = count_preceding_backslashes(bytes, idx + 1);
            if is_odd(bs_count) {
                return Some((idx, idx + 2));
            }
        }
        idx += next_utf8_step(masked, idx);
    }
    None
}

fn extract_preceding_context(raw_tex: &str, eq_start: usize, max_context_bytes: usize) -> String {
    if max_context_bytes == 0 || eq_start == 0 {
        return String::new();
    }
    let capped_end = eq_start.min(raw_tex.len());
    let window_start = ceil_char_boundary(
        raw_tex,
        capped_end.saturating_sub(PRECEDING_CONTEXT_SCAN_BYTES),
    );
    let raw_window = &raw_tex[window_start..capped_end];
    let stripped = strip_latex_comments(raw_window);
    let mut segment = stripped.as_str();
    if let Some(pos) = segment.rfind("\n\n") {
        let after = &segment[pos + 2..];
        if !after.trim().is_empty() {
            segment = after;
        }
    }
    if let Some(pos) = segment.rfind("\\end{")
        && let Some((_, after_end)) = parse_balanced_braces(segment, pos + 4)
    {
        let after = &segment[after_end..];
        if !after.trim().is_empty() {
            segment = after;
        }
    }
    for heading_cmd in ["\\subsubsection", "\\subsection", "\\section"] {
        if let Some(pos) = segment.rfind(heading_cmd) {
            let mut cursor = pos + heading_cmd.len();
            let seg_bytes = segment.as_bytes();
            if seg_bytes.get(cursor) == Some(&b'*') {
                cursor += 1;
            }
            cursor = skip_ascii_whitespace(seg_bytes, cursor);
            if let Some((_, after_opt)) = parse_optional_brackets(segment, cursor) {
                cursor = skip_ascii_whitespace(seg_bytes, after_opt);
            }
            if let Some((_, after_title)) = parse_balanced_braces(segment, cursor) {
                let after = &segment[after_title..];
                if !after.trim().is_empty() {
                    segment = after;
                }
            }
        }
    }
    let cleaned = clean_latex_text(segment);
    tail_utf8_bytes(&cleaned, max_context_bytes)
}

fn extract_equations(
    raw_tex: &str,
    masked: &str,
    limits: &PaperParseLimits,
) -> Vec<ParsedEquation> {
    let bytes = masked.as_bytes();
    let mut equations = Vec::new();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' {
            if let Some((env_name, body_start)) = match_env_tag(masked, idx, "begin")
                && is_equation_env(&env_name)
            {
                if let Some((end_start, end_after)) =
                    find_matching_env_end(masked, &env_name, body_start)
                {
                    let inner_stripped = strip_latex_comments(&raw_tex[body_start..end_start]);
                    let label = extract_first_label(&inner_stripped);
                    let context = extract_preceding_context(raw_tex, idx, limits.max_context_bytes);
                    equations.push(ParsedEquation {
                        label,
                        environment: env_name,
                        latex: inner_stripped.trim().to_owned(),
                        context,
                        byte_start: idx,
                        byte_end: end_after,
                    });
                    idx = end_after;
                    continue;
                }
                idx = body_start;
                continue;
            }
            if bytes.get(idx + 1) == Some(&b'[')
                && is_odd(count_preceding_backslashes(bytes, idx + 1))
            {
                let body_start = idx + 2;
                if let Some((end_start, end_after)) = find_display_math_end(masked, body_start) {
                    let inner_stripped = strip_latex_comments(&raw_tex[body_start..end_start]);
                    let label = extract_first_label(&inner_stripped);
                    let context = extract_preceding_context(raw_tex, idx, limits.max_context_bytes);
                    equations.push(ParsedEquation {
                        label,
                        environment: "display_math".to_owned(),
                        latex: inner_stripped.trim().to_owned(),
                        context,
                        byte_start: idx,
                        byte_end: end_after,
                    });
                    idx = end_after;
                    continue;
                }
                idx = body_start;
                continue;
            }
            idx += 1;
            continue;
        }
        idx += next_utf8_step(masked, idx);
    }
    equations
}

fn is_tabular_env(env: &str) -> bool {
    matches!(env, "tabular" | "tabular*" | "tabularx")
}

fn skip_tabular_header_args(input: &str, env_name: &str, mut pos: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    if matches!(env_name, "tabular*" | "tabularx") {
        pos = skip_ascii_whitespace(bytes, pos);
        let (_, after_width) = parse_balanced_braces(input, pos)?;
        pos = after_width;
    }
    pos = skip_ascii_whitespace(bytes, pos);
    if bytes.get(pos) == Some(&b'[') {
        let (_, after_opt) = parse_optional_brackets(input, pos)?;
        pos = after_opt;
    }
    pos = skip_ascii_whitespace(bytes, pos);
    let (_, after_colspec) = parse_balanced_braces(input, pos)?;
    Some(after_colspec)
}

fn split_tabular_rows(body: &str) -> Vec<&str> {
    let bytes = body.as_bytes();
    let mut rows = Vec::new();
    let mut brace_depth = 0usize;
    let mut nested_tabular_depth = 0usize;
    let mut row_start = 0usize;
    let mut idx = 0usize;
    while idx < bytes.len() {
        match bytes[idx] {
            b'{' if !is_escaped_at(bytes, idx) => {
                brace_depth = brace_depth.saturating_add(1);
                idx += 1;
            }
            b'}' if !is_escaped_at(bytes, idx) => {
                brace_depth = brace_depth.saturating_sub(1);
                idx += 1;
            }
            b'\\' => {
                if let Some((env_name, after_begin)) = match_env_tag(body, idx, "begin")
                    && is_tabular_env(&env_name)
                {
                    nested_tabular_depth = nested_tabular_depth.saturating_add(1);
                    idx = after_begin;
                    continue;
                }
                if let Some((env_name, after_end)) = match_env_tag(body, idx, "end")
                    && is_tabular_env(&env_name)
                {
                    nested_tabular_depth = nested_tabular_depth.saturating_sub(1);
                    idx = after_end;
                    continue;
                }
                if brace_depth == 0 && nested_tabular_depth == 0 {
                    if bytes.get(idx + 1) == Some(&b'\\') && is_command_backslash_at(bytes, idx) {
                        rows.push(&body[row_start..idx]);
                        let mut next_pos = idx + 2;
                        if bytes.get(next_pos) == Some(&b'*') {
                            next_pos += 1;
                        }
                        let opt_pos = skip_ascii_whitespace(bytes, next_pos);
                        if bytes.get(opt_pos) == Some(&b'[')
                            && let Some((_, after_opt)) = parse_optional_brackets(body, opt_pos)
                        {
                            next_pos = after_opt;
                        }
                        row_start = next_pos;
                        idx = next_pos;
                        continue;
                    }
                    if is_odd(count_preceding_backslashes(bytes, idx + 1)) {
                        let (cmd, after_cmd) = read_ascii_alpha_command(body, idx + 1);
                        if cmd == "tabularnewline" {
                            rows.push(&body[row_start..idx]);
                            let mut next_pos = after_cmd;
                            let opt_pos = skip_ascii_whitespace(bytes, next_pos);
                            if bytes.get(opt_pos) == Some(&b'[')
                                && let Some((_, after_opt)) = parse_optional_brackets(body, opt_pos)
                            {
                                next_pos = after_opt;
                            }
                            row_start = next_pos;
                            idx = next_pos;
                            continue;
                        }
                    }
                }
                idx += 1;
            }
            byte if byte < 0x80 => {
                idx += 1;
            }
            _ => {
                idx += next_utf8_step(body, idx);
            }
        }
    }
    if row_start < body.len() {
        rows.push(&body[row_start..]);
    }
    rows
}

fn strip_table_rule_macros(input: &str) -> (String, bool, bool) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut saw_midrule = false;
    let mut saw_hline = false;
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' && is_odd(count_preceding_backslashes(bytes, idx + 1)) {
            let (cmd, after_cmd) = read_ascii_alpha_command(input, idx + 1);
            match cmd {
                "toprule" | "midrule" | "bottomrule" | "addlinespace" => {
                    if cmd == "midrule" {
                        saw_midrule = true;
                    }
                    let opt_pos = skip_ascii_whitespace(bytes, after_cmd);
                    if bytes.get(opt_pos) == Some(&b'[') {
                        if let Some((_, after_opt)) = parse_optional_brackets(input, opt_pos) {
                            idx = after_opt;
                        } else {
                            idx = bytes.len();
                        }
                    } else {
                        idx = after_cmd;
                    }
                    continue;
                }
                "hline" => {
                    saw_hline = true;
                    idx = after_cmd;
                    continue;
                }
                "centering" => {
                    idx = after_cmd;
                    continue;
                }
                "cline" | "rowcolor" => {
                    let arg_pos = skip_ascii_whitespace(bytes, after_cmd);
                    if bytes.get(arg_pos) == Some(&b'{') {
                        if let Some((_, after_arg)) = parse_balanced_braces(input, arg_pos) {
                            idx = after_arg;
                        } else {
                            idx = bytes.len();
                        }
                    } else {
                        idx = after_cmd;
                    }
                    continue;
                }
                "cmidrule" => {
                    let mut pos = skip_ascii_whitespace(bytes, after_cmd);
                    for _ in 0..2 {
                        if bytes.get(pos) == Some(&b'(') {
                            if let Some((_, next_pos)) = parse_optional_parens(input, pos) {
                                pos = skip_ascii_whitespace(bytes, next_pos);
                            } else {
                                pos = bytes.len();
                                break;
                            }
                        } else if bytes.get(pos) == Some(&b'[') {
                            if let Some((_, next_pos)) = parse_optional_brackets(input, pos) {
                                pos = skip_ascii_whitespace(bytes, next_pos);
                            } else {
                                pos = bytes.len();
                                break;
                            }
                        }
                    }
                    if bytes.get(pos) == Some(&b'{') {
                        if let Some((_, after_arg)) = parse_balanced_braces(input, pos) {
                            idx = after_arg;
                        } else {
                            idx = bytes.len();
                        }
                    } else {
                        idx = pos;
                    }
                    continue;
                }
                "specialrule" => {
                    let mut pos = after_cmd;
                    for _ in 0..3 {
                        pos = skip_ascii_whitespace(bytes, pos);
                        if let Some((_, next_pos)) = parse_balanced_braces(input, pos) {
                            pos = next_pos;
                        } else {
                            pos = bytes.len();
                            break;
                        }
                    }
                    idx = pos;
                    continue;
                }
                _ => {}
            }
        }
        let step = next_utf8_step(input, idx);
        out.push_str(&input[idx..idx + step]);
        idx += step;
    }
    (out, saw_midrule, saw_hline)
}

fn split_row_cells(row: &str) -> Vec<&str> {
    let bytes = row.as_bytes();
    let mut cells = Vec::new();
    let mut brace_depth = 0usize;
    let mut start = 0usize;
    let mut idx = 0usize;
    while idx < bytes.len() {
        match bytes[idx] {
            b'{' if !is_escaped_at(bytes, idx) => {
                brace_depth = brace_depth.saturating_add(1);
                idx += 1;
            }
            b'}' if !is_escaped_at(bytes, idx) => {
                brace_depth = brace_depth.saturating_sub(1);
                idx += 1;
            }
            b'&' if brace_depth == 0 && !is_escaped_at(bytes, idx) => {
                cells.push(&row[start..idx]);
                start = idx + 1;
                idx += 1;
            }
            byte if byte < 0x80 => {
                idx += 1;
            }
            _ => {
                idx += next_utf8_step(row, idx);
            }
        }
    }
    cells.push(&row[start..]);
    cells
}

fn parse_multicolumn_cell(raw_cell: &str) -> Option<(usize, String)> {
    let trimmed = raw_cell.trim();
    let bytes = trimmed.as_bytes();
    if bytes.first() != Some(&b'\\') {
        return None;
    }
    let (cmd, after_cmd) = read_ascii_alpha_command(trimmed, 1);
    if cmd != "multicolumn" {
        return None;
    }
    let pos1 = skip_ascii_whitespace(bytes, after_cmd);
    let (span_raw, after_span) = parse_balanced_braces(trimmed, pos1)?;
    let pos2 = skip_ascii_whitespace(bytes, after_span);
    let (_, after_spec) = parse_balanced_braces(trimmed, pos2)?;
    let pos3 = skip_ascii_whitespace(bytes, after_spec);
    let (content_raw, _) = parse_balanced_braces(trimmed, pos3)?;
    let span = span_raw
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .unwrap_or(1)
        .min(MAX_MULTICOLUMN_SPAN);
    Some((span, content_raw.trim().to_owned()))
}

fn has_cell_emphasis(raw_cell: &str) -> bool {
    let bytes = raw_cell.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' && is_odd(count_preceding_backslashes(bytes, idx + 1)) {
            let (cmd, after_cmd) = read_ascii_alpha_command(raw_cell, idx + 1);
            if matches!(
                cmd,
                "textbf" | "mathbf" | "emph" | "boldsymbol" | "bfseries" | "bf"
            ) {
                return true;
            }
            idx = after_cmd;
            continue;
        }
        idx += next_utf8_step(raw_cell, idx);
    }
    false
}

#[derive(Clone)]
struct TableCellData {
    cleaned: String,
    raw: String,
    is_emphasis: bool,
}

struct ParsedRowData {
    cells: Vec<TableCellData>,
    preceded_by_midrule: bool,
    preceded_by_hline: bool,
}

fn parse_tabular_rows(tabular_body: &str) -> Vec<ParsedRowData> {
    let raw_rows = split_tabular_rows(tabular_body);
    let mut parsed_rows = Vec::new();
    let mut pending_midrule = false;
    let mut pending_hline = false;
    for raw_row in raw_rows {
        let (without_rules, saw_midrule, saw_hline) = strip_table_rule_macros(raw_row);
        let preceded_by_midrule = pending_midrule || saw_midrule;
        let preceded_by_hline = pending_hline || saw_hline;
        if without_rules.trim().is_empty() {
            pending_midrule = preceded_by_midrule;
            pending_hline = preceded_by_hline;
            continue;
        }
        pending_midrule = false;
        pending_hline = false;

        let raw_cells = split_row_cells(&without_rules);
        let mut cells = Vec::new();
        for raw_cell in raw_cells {
            let trimmed_raw = raw_cell.trim();
            if let Some((span, inner_raw)) = parse_multicolumn_cell(trimmed_raw) {
                let is_emphasis = has_cell_emphasis(&inner_raw);
                let cleaned = clean_latex_text(&inner_raw);
                for _ in 0..span {
                    cells.push(TableCellData {
                        cleaned: cleaned.clone(),
                        raw: inner_raw.clone(),
                        is_emphasis,
                    });
                }
            } else {
                let is_emphasis = has_cell_emphasis(trimmed_raw);
                let cleaned = clean_latex_text(trimmed_raw);
                cells.push(TableCellData {
                    cleaned,
                    raw: trimmed_raw.to_owned(),
                    is_emphasis,
                });
            }
        }
        if cells.iter().all(|cell| cell.cleaned.is_empty()) {
            continue;
        }
        parsed_rows.push(ParsedRowData {
            cells,
            preceded_by_midrule,
            preceded_by_hline,
        });
    }
    parsed_rows
}

fn row_has_numeric_cell(row: &ParsedRowData) -> bool {
    row.cells
        .iter()
        .skip(1)
        .any(|cell| parse_numeric_cell(&cell.raw).is_some())
}

fn merge_header_rows(header_rows: &[ParsedRowData]) -> Vec<String> {
    let max_cols = header_rows
        .iter()
        .map(|row| row.cells.len())
        .max()
        .unwrap_or(0);
    let mut headers = Vec::with_capacity(max_cols);
    for col_idx in 0..max_cols {
        let mut parts: Vec<&str> = Vec::new();
        for row in header_rows {
            if let Some(cell) = row.cells.get(col_idx) {
                let text = cell.cleaned.trim();
                if !text.is_empty() && parts.last().copied() != Some(text) {
                    parts.push(text);
                }
            }
        }
        headers.push(parts.join(" "));
    }
    headers
}

fn split_headers_and_data(rows: Vec<ParsedRowData>) -> (Vec<String>, Vec<Vec<TableCellData>>) {
    if rows.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let first_midrule_idx = rows
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, row)| row.preceded_by_midrule)
        .map(|(idx, _)| idx);
    let first_hline_idx = rows
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, row)| row.preceded_by_hline)
        .map(|(idx, _)| idx);

    let header_end = match first_midrule_idx.or(first_hline_idx) {
        Some(sep_idx)
            if sep_idx <= MAX_HEADER_MERGE_ROWS
                && rows[1..sep_idx]
                    .iter()
                    .all(|row| !row_has_numeric_cell(row)) =>
        {
            sep_idx
        }
        _ => 1,
    };

    let headers = merge_header_rows(&rows[..header_end]);
    let data_rows = rows
        .into_iter()
        .skip(header_end)
        .map(|row| row.cells)
        .collect();
    (headers, data_rows)
}

fn build_table_summary(caption: Option<&str>, headers: &[String], rows: &[Vec<String>]) -> String {
    let mut lines = Vec::new();
    if let Some(cap) = caption
        && !cap.is_empty()
    {
        lines.push(cap.to_owned());
    }
    if !headers.is_empty() {
        lines.push(headers.join("\t"));
    }
    for row in rows {
        lines.push(row.join("\t"));
    }
    lines.join("\n")
}

fn is_valid_float_lexeme(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut idx = 0usize;
    if matches!(bytes[idx], b'+' | b'-') {
        idx += 1;
    }
    let mut digits_before_dot = 0usize;
    while idx < bytes.len() && bytes[idx].is_ascii_digit() {
        digits_before_dot += 1;
        idx += 1;
    }
    let mut digits_after_dot = 0usize;
    if idx < bytes.len() && bytes[idx] == b'.' {
        idx += 1;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            digits_after_dot += 1;
            idx += 1;
        }
    }
    if digits_before_dot == 0 && digits_after_dot == 0 {
        return false;
    }
    if idx < bytes.len() && matches!(bytes[idx], b'e' | b'E') {
        idx += 1;
        if idx < bytes.len() && matches!(bytes[idx], b'+' | b'-') {
            idx += 1;
        }
        let mut exp_digits = 0usize;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            exp_digits += 1;
            idx += 1;
        }
        if exp_digits == 0 {
            return false;
        }
    }
    idx == bytes.len()
}

fn parse_numeric_cell(raw_cell: &str) -> Option<(f64, Option<String>)> {
    let cleaned = clean_latex_text(raw_cell).replace('\u{2212}', "-");
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return None;
    }
    if matches!(trimmed, "-" | "--" | "---" | "\u{2013}" | "\u{2014}") {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "n/a" | "na" | "none" | "null" | "nan" | "inf" | "+inf" | "-inf" | "infinity"
    ) {
        return None;
    }

    let (left_raw, right_raw) = if let Some((left, right)) = trimmed.split_once('±') {
        (left.trim(), Some(right.trim()))
    } else if let Some((left, right)) = trimmed.split_once("+/-") {
        (left.trim(), Some(right.trim()))
    } else {
        (trimmed, None)
    };

    let mut has_percent = false;
    let left_num = if let Some(stripped) = left_raw.strip_suffix('%') {
        has_percent = true;
        stripped.trim()
    } else {
        left_raw
    };
    if !is_valid_float_lexeme(left_num) {
        return None;
    }
    if let Some(right_part) = right_raw {
        let right_num = if let Some(stripped) = right_part.strip_suffix('%') {
            has_percent = true;
            stripped.trim()
        } else {
            right_part
        };
        if !is_valid_float_lexeme(right_num) {
            return None;
        }
        let uncertainty = right_num.parse::<f64>().ok()?;
        if !uncertainty.is_finite() || uncertainty < 0.0 {
            return None;
        }
    }

    let parsed = left_num.parse::<f64>().ok()?;
    if !parsed.is_finite() {
        return None;
    }
    let normalized = if parsed == 0.0 { 0.0 } else { parsed };
    let unit = if has_percent {
        Some("%".to_owned())
    } else {
        None
    };
    Some((normalized, unit))
}

fn infer_claim_goal(header: &str) -> ParsedClaimGoal {
    let lower = header.to_ascii_lowercase();
    if header.contains('↓') || lower.contains("\\downarrow") {
        return ParsedClaimGoal::Min;
    }
    if header.contains('↑') || lower.contains("\\uparrow") {
        return ParsedClaimGoal::Max;
    }

    let mut tokens: Vec<&str> = Vec::new();
    let mut alpha_prefixes: Vec<&str> = Vec::new();
    for raw_tok in lower.split(|ch: char| !ch.is_ascii_alphanumeric()) {
        if raw_tok.is_empty() {
            continue;
        }
        tokens.push(raw_tok);
        let alpha_len = raw_tok
            .bytes()
            .take_while(|byte| byte.is_ascii_alphabetic())
            .count();
        if alpha_len > 0 && alpha_len < raw_tok.len() {
            alpha_prefixes.push(&raw_tok[..alpha_len]);
        }
    }

    if tokens
        .iter()
        .chain(alpha_prefixes.iter())
        .any(|tok| LOWER_IS_BETTER_EXACT_TOKENS.contains(tok))
        || LOWER_IS_BETTER_SUBSTRINGS
            .iter()
            .any(|sub| lower.contains(sub))
    {
        return ParsedClaimGoal::Min;
    }
    if tokens
        .iter()
        .chain(alpha_prefixes.iter())
        .any(|tok| HIGHER_IS_BETTER_EXACT_TOKENS.contains(tok))
        || HIGHER_IS_BETTER_SUBSTRINGS
            .iter()
            .any(|sub| lower.contains(sub))
    {
        return ParsedClaimGoal::Max;
    }
    ParsedClaimGoal::Max
}

fn preferred_method_rank(method_label: &str, preferred_lower: &str) -> u8 {
    let lower = method_label.to_ascii_lowercase();
    if lower == preferred_lower {
        0
    } else if lower.contains(preferred_lower) {
        1
    } else {
        2
    }
}

fn find_inner_tabular(masked_slice: &str) -> Option<(usize, usize)> {
    let bytes = masked_slice.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\\'
            && let Some((env_name, after_begin)) = match_env_tag(masked_slice, idx, "begin")
            && is_tabular_env(&env_name)
        {
            let body_start = skip_tabular_header_args(masked_slice, &env_name, after_begin)?;
            let (end_start, _) = find_matching_env_end(masked_slice, &env_name, body_start)?;
            return Some((body_start, end_start));
        }
        idx += next_utf8_step(masked_slice, idx);
    }
    None
}

fn collect_claims_from_table(
    table_id: &str,
    headers: &[String],
    data_rows: &[Vec<TableCellData>],
    claims: &mut Vec<ParsedClaim>,
    seen: &mut HashMap<(String, String, String), usize>,
) {
    for row in data_rows {
        let Some(first_cell) = row.first() else {
            continue;
        };
        let method_label = first_cell.cleaned.trim();
        if method_label.is_empty() {
            continue;
        }
        for (col_idx, cell) in row.iter().enumerate().skip(1) {
            let Some((value, unit)) = parse_numeric_cell(&cell.raw) else {
                continue;
            };
            let metric_name = headers
                .get(col_idx)
                .map(|h| h.trim())
                .filter(|h| !h.is_empty())
                .map_or_else(|| format!("col_{col_idx}"), str::to_owned);
            let goal = infer_claim_goal(&metric_name);
            let candidate = ParsedClaim {
                table_id: table_id.to_owned(),
                method_label: method_label.to_owned(),
                metric_name: metric_name.clone(),
                goal,
                value,
                raw_cell: cell.raw.clone(),
                is_emphasis: cell.is_emphasis,
                unit,
            };
            let key = (table_id.to_owned(), method_label.to_owned(), metric_name);
            if let Some(&existing_idx) = seen.get(&key) {
                if !claims[existing_idx].is_emphasis && candidate.is_emphasis {
                    claims[existing_idx] = candidate;
                }
            } else {
                let next_idx = claims.len();
                seen.insert(key, next_idx);
                claims.push(candidate);
            }
        }
    }
}

fn extract_tables_and_claims(
    raw_tex: &str,
    masked: &str,
    preferred_method: Option<&str>,
    limits: &PaperParseLimits,
) -> (Vec<ParsedTable>, Vec<ParsedClaim>) {
    let bytes = masked.as_bytes();
    let mut tables = Vec::new();
    let mut claims = Vec::new();
    let mut seen_claims: HashMap<(String, String, String), usize> = HashMap::new();
    let mut table_ordinal = 0usize;
    let mut idx = 0usize;

    while idx < bytes.len() {
        if bytes[idx] == b'\\'
            && let Some((env_name, after_begin)) = match_env_tag(masked, idx, "begin")
        {
            if matches!(env_name.as_str(), "table" | "table*") {
                if let Some((end_start, end_after)) =
                    find_matching_env_end(masked, &env_name, after_begin)
                {
                    let wrapper_masked = &masked[after_begin..end_start];
                    let wrapper_stripped = strip_latex_comments(&raw_tex[after_begin..end_start]);
                    if let Some((tab_rel_start, tab_rel_end)) = find_inner_tabular(wrapper_masked) {
                        table_ordinal = table_ordinal.saturating_add(1);
                        let caption = extract_first_caption(&wrapper_stripped);
                        let label = extract_first_label(&wrapper_stripped);
                        let table_id = label
                            .clone()
                            .unwrap_or_else(|| format!("table-{table_ordinal}"));
                        let tab_abs_start = after_begin + tab_rel_start;
                        let tab_abs_end = after_begin + tab_rel_end;
                        let tabular_stripped =
                            strip_latex_comments(&raw_tex[tab_abs_start..tab_abs_end]);
                        let parsed_rows = parse_tabular_rows(&tabular_stripped);
                        let (headers, data_rows) = split_headers_and_data(parsed_rows);
                        let rows_text: Vec<Vec<String>> = data_rows
                            .iter()
                            .map(|row| row.iter().map(|cell| cell.cleaned.clone()).collect())
                            .collect();
                        let summary_text =
                            build_table_summary(caption.as_deref(), &headers, &rows_text);
                        collect_claims_from_table(
                            &table_id,
                            &headers,
                            &data_rows,
                            &mut claims,
                            &mut seen_claims,
                        );
                        tables.push(ParsedTable {
                            table_id,
                            label,
                            caption,
                            headers,
                            rows: rows_text,
                            summary_text,
                            byte_start: idx,
                            byte_end: end_after,
                        });
                    }
                    idx = end_after;
                    continue;
                }
                idx = after_begin;
                continue;
            }
            if is_tabular_env(&env_name) {
                if let Some(body_start) = skip_tabular_header_args(masked, &env_name, after_begin)
                    && let Some((end_start, end_after)) =
                        find_matching_env_end(masked, &env_name, body_start)
                {
                    table_ordinal = table_ordinal.saturating_add(1);
                    let tabular_stripped = strip_latex_comments(&raw_tex[body_start..end_start]);
                    let label = extract_first_label(&tabular_stripped);
                    let table_id = label
                        .clone()
                        .unwrap_or_else(|| format!("table-{table_ordinal}"));
                    let parsed_rows = parse_tabular_rows(&tabular_stripped);
                    let (headers, data_rows) = split_headers_and_data(parsed_rows);
                    let rows_text: Vec<Vec<String>> = data_rows
                        .iter()
                        .map(|row| row.iter().map(|cell| cell.cleaned.clone()).collect())
                        .collect();
                    let summary_text = build_table_summary(None, &headers, &rows_text);
                    collect_claims_from_table(
                        &table_id,
                        &headers,
                        &data_rows,
                        &mut claims,
                        &mut seen_claims,
                    );
                    tables.push(ParsedTable {
                        table_id,
                        label,
                        caption: None,
                        headers,
                        rows: rows_text,
                        summary_text,
                        byte_start: idx,
                        byte_end: end_after,
                    });
                    idx = end_after;
                    continue;
                }
                idx = after_begin;
                continue;
            }
        }
        idx += next_utf8_step(masked, idx);
    }

    if let Some(pref) = preferred_method.map(str::trim).filter(|s| !s.is_empty()) {
        let pref_lower = pref.to_ascii_lowercase();
        claims.sort_by_key(|claim| preferred_method_rank(&claim.method_label, &pref_lower));
    }
    claims.truncate(limits.max_claims);
    (tables, claims)
}

pub fn parse_latex_paper(
    doc_id: &str,
    raw_tex: &str,
    preferred_method: Option<&str>,
    limits: &PaperParseLimits,
) -> ParsedPaper {
    let masked = mask_latex_comments_preserving_offsets(raw_tex);
    let sections = extract_sections(doc_id, raw_tex, &masked);
    let equations = extract_equations(raw_tex, &masked, limits);
    let (tables, claims) = extract_tables_and_claims(raw_tex, &masked, preferred_method, limits);
    ParsedPaper {
        sections,
        equations,
        tables,
        claims,
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    use siftrun_core::{CoreError, ErrorCode, sha256_hex};

    use super::{
        PaperParseLimits, ParsedClaimGoal, expand_latex_inputs, infer_claim_goal,
        parse_latex_paper, parse_numeric_cell, strip_latex_comments,
    };

    struct TempDirGuard {
        path: PathBuf,
        junctions: Vec<PathBuf>,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Result<Self, Box<dyn Error>> {
            let pid = std::process::id();
            for attempt in 0..64u64 {
                let nanos = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|duration| duration.as_nanos())
                    .unwrap_or(0);
                let candidate = std::env::temp_dir().join(format!(
                    "siftrun_paper_parser_{label}_{pid}_{nanos}_{attempt}"
                ));
                match std::fs::create_dir(&candidate) {
                    Ok(()) => {
                        return Ok(Self {
                            path: candidate,
                            junctions: Vec::new(),
                        });
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(err) => return Err(Box::new(err)),
                }
            }
            Err("failed to allocate unique temporary directory".into())
        }

        fn write_rel(&self, rel: &str, content: &str) -> Result<PathBuf, Box<dyn Error>> {
            let full = self.path.join(rel);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&full, content.as_bytes())?;
            Ok(full)
        }

        fn path(&self) -> &Path {
            &self.path
        }

        #[cfg(windows)]
        fn register_junction(&mut self, junction_path: PathBuf) {
            self.junctions.push(junction_path);
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            for junction in &self.junctions {
                let _ = std::fs::remove_dir(junction);
            }
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    const REALISTIC_ML_PAPER: &str = r#"\documentclass{article}
\begin{document}
\begin{abstract}
We present SiftNet for efficient vision-language pretraining.
\end{abstract}

% \section{Commented Out Section}
\section[Intro]{Introduction \label{sec:intro}}
Deep learning models benefit from structured pruning \cite{lecun1990}.
See Section \ref{sec:method} for full details.

\section{\textbf{Method} and \emph{Objective}}
We minimize the regularized cross-entropy loss over mini-batches:
\begin{align}
\mathcal{L}(\theta) &= -\frac{1}{N}\sum_{i=1}^{N} \log p_\theta(y_i \mid x_i) + \lambda \|\theta\|_2^2 \label{eq:loss}
\end{align}

\subsection{Sparse \texttt{Attention} Block}
Each block computes scaled dot products as follows:
\[
\mathrm{Attn}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right) V
\]

\subsubsection{Hardware Scheduling}
We fuse softmax with matrix multiplication on GPU warps.

\section*{Experiments}
Main benchmark metrics are reported in Table \ref{tab:main}.
\begin{table*}[t]
\centering
\caption{Main benchmark results on ImageNet-1K and WikiText-103 \label{tab:main}}
\begin{tabular}{lcccc}
\toprule
\multirow{2}{*}{Method} & \multicolumn{2}{c}{ImageNet} & \multicolumn{1}{c}{WikiText} & \multicolumn{1}{c}{Latency} \\
\cmidrule(lr){2-3} \cmidrule(lr){4-4} \cmidrule(lr){5-5}
 & Top-1 Acc (\%) $\uparrow$ & Loss $\downarrow$ & PPL $\downarrow$ & Error \\
\midrule
Baseline & 78.2 $\pm$ 0.4 & 0.412 & 18.7 & -- \\[2pt]
PriorNet & N/A & 0.350 & 15.2 & 0.145 \\
\midrule
\textbf{SiftNet} & \textbf{82.5}\% & \textbf{0.203} $\pm$ 0.004 & \textbf{11.4} & \textbf{0.091} \\
\bottomrule
\end{tabular}
\end{table*}
\end{document}
"#;

    #[test]
    fn strip_latex_comments_handles_backslash_parity_and_utf8() {
        assert_eq!(
            strip_latex_comments("hello % comment\nworld"),
            "hello \nworld"
        );
        assert_eq!(strip_latex_comments("50\\% done % tail\n"), "50\\% done \n");
        assert_eq!(
            strip_latex_comments("row \\\\% comment\nnext"),
            "row \\\\\nnext"
        );
        assert_eq!(
            strip_latex_comments("row \\\\\\% kept % dropped\n"),
            "row \\\\\\% kept \n"
        );
        assert_eq!(
            strip_latex_comments("row \\\\\\\\% dropped\n"),
            "row \\\\\\\\\n"
        );
        assert_eq!(
            strip_latex_comments("精度 82.5\\% % 中文注释 ↓↑±\n下一行"),
            "精度 82.5\\% \n下一行"
        );
        assert_eq!(strip_latex_comments("% only comment at eof"), "");
        assert_eq!(strip_latex_comments("alpha \\% beta"), "alpha \\% beta");
    }

    #[test]
    fn parse_realistic_ml_paper_extracts_sections_equations_tables_and_claims()
    -> Result<(), Box<dyn Error>> {
        let limits = PaperParseLimits::default();
        let parsed = parse_latex_paper("doc_siftnet", REALISTIC_ML_PAPER, Some("SiftNet"), &limits);

        assert_eq!(parsed.sections.len(), 5);
        assert_eq!(parsed.sections[0].level, 1);
        assert_eq!(parsed.sections[0].title, "Introduction");
        assert_eq!(parsed.sections[0].heading_path, "Introduction");
        assert_eq!(
            parsed.sections[0].section_id,
            sha256_hex(b"doc_siftnet|Introduction")[..12]
        );
        assert!(parsed.sections[0].text.contains("structured pruning"));

        assert_eq!(parsed.sections[1].level, 1);
        assert_eq!(parsed.sections[1].title, "Method and Objective");
        assert_eq!(parsed.sections[1].heading_path, "Method and Objective");
        assert!(parsed.sections[1].text.contains("Sparse"));

        assert_eq!(parsed.sections[2].level, 2);
        assert_eq!(parsed.sections[2].title, "Sparse Attention Block");
        assert_eq!(
            parsed.sections[2].heading_path,
            "Method and Objective > Sparse Attention Block"
        );
        assert!(parsed.sections[2].byte_start >= parsed.sections[1].byte_start);
        assert!(parsed.sections[2].byte_end <= parsed.sections[1].byte_end);

        assert_eq!(parsed.sections[3].level, 3);
        assert_eq!(parsed.sections[3].title, "Hardware Scheduling");
        assert_eq!(
            parsed.sections[3].heading_path,
            "Method and Objective > Sparse Attention Block > Hardware Scheduling"
        );

        assert_eq!(parsed.sections[4].level, 1);
        assert_eq!(parsed.sections[4].title, "Experiments");
        assert_eq!(parsed.sections[4].heading_path, "Experiments");
        assert_eq!(parsed.sections[4].byte_end, REALISTIC_ML_PAPER.len());

        for sec in &parsed.sections {
            assert!(REALISTIC_ML_PAPER.is_char_boundary(sec.byte_start));
            assert!(REALISTIC_ML_PAPER.is_char_boundary(sec.byte_end));
            assert!(sec.byte_start <= sec.byte_end);
        }

        assert_eq!(parsed.equations.len(), 2);
        assert_eq!(parsed.equations[0].environment, "align");
        assert_eq!(parsed.equations[0].label.as_deref(), Some("eq:loss"));
        assert!(parsed.equations[0].latex.contains("\\mathcal{L}(\\theta)"));
        assert!(parsed.equations[0].context.contains("cross-entropy loss"));
        assert!(parsed.equations[0].context.len() <= limits.max_context_bytes);
        assert_eq!(parsed.equations[1].environment, "display_math");
        assert_eq!(parsed.equations[1].label, None);
        assert!(
            parsed.equations[1]
                .latex
                .contains("\\mathrm{Attn}(Q, K, V)")
        );

        assert_eq!(parsed.tables.len(), 1);
        let table = &parsed.tables[0];
        assert_eq!(table.table_id, "tab:main");
        assert_eq!(table.label.as_deref(), Some("tab:main"));
        assert_eq!(
            table.caption.as_deref(),
            Some("Main benchmark results on ImageNet-1K and WikiText-103")
        );
        assert_eq!(
            table.headers,
            vec![
                "Method",
                "ImageNet Top-1 Acc (%) ↑",
                "ImageNet Loss ↓",
                "WikiText PPL ↓",
                "Latency Error",
            ]
        );
        assert_eq!(table.rows.len(), 3);
        assert_eq!(table.rows[0][0], "Baseline");
        assert_eq!(table.rows[1][1], "N/A");
        assert_eq!(table.rows[2][0], "SiftNet");
        assert!(table.summary_text.contains("Main benchmark results"));
        assert!(
            table
                .summary_text
                .contains("Method\tImageNet Top-1 Acc (%) ↑")
        );
        assert!(table.summary_text.contains("SiftNet\t82.5%\t0.203 ± 0.004"));

        assert_eq!(parsed.claims.len(), 10);
        for claim in &parsed.claims[..4] {
            assert_eq!(claim.method_label, "SiftNet");
            assert!(claim.is_emphasis);
        }
        assert_eq!(parsed.claims[0].value, 82.5);
        assert_eq!(parsed.claims[0].unit.as_deref(), Some("%"));
        assert_eq!(parsed.claims[0].goal, ParsedClaimGoal::Max);
        assert_eq!(parsed.claims[1].value, 0.203);
        assert_eq!(parsed.claims[1].unit, None);
        assert_eq!(parsed.claims[1].goal, ParsedClaimGoal::Min);
        assert_eq!(parsed.claims[2].value, 11.4);
        assert_eq!(parsed.claims[2].goal, ParsedClaimGoal::Min);
        assert_eq!(parsed.claims[3].value, 0.091);
        assert_eq!(parsed.claims[3].goal, ParsedClaimGoal::Min);
        Ok(())
    }

    #[test]
    fn parse_numeric_cell_and_goal_inference_cover_edge_cases() {
        assert_eq!(parse_numeric_cell("0.203"), Some((0.203, None)));
        assert_eq!(
            parse_numeric_cell("82.5%"),
            Some((82.5, Some("%".to_owned())))
        );
        assert_eq!(parse_numeric_cell("1.2e-3"), Some((1.2e-3, None)));
        assert_eq!(parse_numeric_cell("0.203 \\pm 0.004"), Some((0.203, None)));
        assert_eq!(parse_numeric_cell("82.5 $\\pm$ 0.3"), Some((82.5, None)));
        assert_eq!(parse_numeric_cell("-0.42"), Some((-0.42, None)));
        assert_eq!(parse_numeric_cell("$0.91$"), Some((0.91, None)));
        assert_eq!(
            parse_numeric_cell("\\textbf{82.5}\\%"),
            Some((82.5, Some("%".to_owned())))
        );
        assert_eq!(parse_numeric_cell("--"), None);
        assert_eq!(parse_numeric_cell("-"), None);
        assert_eq!(parse_numeric_cell("N/A"), None);
        assert_eq!(parse_numeric_cell("—"), None);
        assert_eq!(parse_numeric_cell(""), None);
        assert_eq!(parse_numeric_cell("NaN"), None);
        assert_eq!(parse_numeric_cell("inf"), None);
        assert_eq!(parse_numeric_cell("1e400"), None);

        for min_header in [
            "Train Loss",
            "PPL",
            "Perplexity",
            "FID-50k",
            "FID Score",
            "WER (%)",
            "CER",
            "MAE",
            "MSE",
            "RMSE",
            "Top-1 Error",
            "Err.",
            "NLL",
            "BPD",
            "Metric ↓",
            "Metric $\\downarrow$",
        ] {
            assert_eq!(
                infer_claim_goal(min_header),
                ParsedClaimGoal::Min,
                "{min_header}"
            );
        }

        for max_header in [
            "Top-1 Acc (%)",
            "Percent Accuracy",
            "Answer F1",
            "BLEU-4",
            "ROUGE-L",
            "mAP@50",
            "PSNR",
            "SSIM",
            "ROC-AUC",
            "Quality Score",
            "Precision",
            "Recall",
            "Previous IoU",
            "mIoU",
            "Custom ↑",
            "Custom $\\uparrow$",
            "Unspecified Metric",
        ] {
            assert_eq!(
                infer_claim_goal(max_header),
                ParsedClaimGoal::Max,
                "{max_header}"
            );
        }
    }

    #[test]
    fn parse_handles_standalone_tabular_dedup_emphasis_and_claim_cap() {
        let tex = r#"
\begin{tabular}{lcc}
Method & Acc & Loss \\
ModelA & 70.1 & 0.50 \\
ModelA & \textbf{71.5} & 0.45 \\
ModelA & 72.9 & 0.40 \\
ModelB & 68.0 & 0.60 \\
\end{tabular}
"#;
        let parsed = parse_latex_paper("doc_dup", tex, None, &PaperParseLimits::default());
        assert_eq!(parsed.tables.len(), 1);
        assert_eq!(parsed.tables[0].table_id, "table-1");
        assert_eq!(parsed.claims.len(), 4);
        assert_eq!(parsed.claims[0].method_label, "ModelA");
        assert_eq!(parsed.claims[0].value, 71.5);
        assert!(parsed.claims[0].is_emphasis);
        assert_eq!(parsed.claims[1].method_label, "ModelA");
        assert_eq!(parsed.claims[1].value, 0.50);
        assert!(!parsed.claims[1].is_emphasis);

        let tight_limits = PaperParseLimits {
            max_claims: 2,
            ..PaperParseLimits::default()
        };
        let capped = parse_latex_paper("doc_dup", tex, Some("ModelB"), &tight_limits);
        assert_eq!(capped.claims.len(), 2);
        assert!(capped.claims.iter().all(|c| c.method_label == "ModelB"));
    }

    #[test]
    fn parse_never_panics_on_malformed_truncated_utf8_and_deep_nesting() {
        let nested_open = "\\textbf{".repeat(5_000);
        let nested_close = "}".repeat(5_000);
        let deep_balanced =
            format!("\\section{{{nested_open}深度学习 αβγ ↓↑±{nested_close}}}\n正文");
        let deep_unclosed = format!("\\section{{{nested_open}未闭合 \\cite{{a");
        let truncated_cases = [
            "\\section{Unclosed title",
            "\\section[Short unclosed{Title}",
            "\\begin{equation} x = 1",
            "\\[ \\alpha + \\beta",
            "\\begin{table}\\caption{Cap}\\begin{tabular}{lc",
            "\\begin{tabular}{lc} A & \\multicolumn{999}{c}{Wide} \\\\ B & 1.0 \\end{tabular}",
            "中文前言 ↓↑± αβγ 深度学习模型训练目标函数定义如下：\n\\begin{equation*} x = 1 \\end{equation*}",
            "\\section{Escaped \\{ Braces \\} \\& Percent \\%}\n\\begin{gather*}a\\\\[4pt]b\\end{gather*}",
            deep_balanced.as_str(),
            deep_unclosed.as_str(),
        ];

        for max_context_bytes in [0, 1, 2, 3, 5, 17, 80] {
            let limits = PaperParseLimits {
                max_context_bytes,
                ..PaperParseLimits::default()
            };
            for case in truncated_cases {
                let parsed = parse_latex_paper("doc_fuzz", case, None, &limits);
                for sec in &parsed.sections {
                    assert!(case.is_char_boundary(sec.byte_start));
                    assert!(case.is_char_boundary(sec.byte_end));
                    assert!(sec.byte_start <= sec.byte_end);
                }
                for eq in &parsed.equations {
                    assert!(case.is_char_boundary(eq.byte_start));
                    assert!(case.is_char_boundary(eq.byte_end));
                    assert!(eq.context.len() <= max_context_bytes);
                }
                for tbl in &parsed.tables {
                    assert!(case.is_char_boundary(tbl.byte_start));
                    assert!(case.is_char_boundary(tbl.byte_end));
                    assert!(tbl.headers.len() <= 64);
                }
            }
        }

        let wide_tbl = parse_latex_paper(
            "doc_wide",
            "\\begin{tabular}{lc}\nMethod & \\multicolumn{999}{c}{Wide} \\\\\nM1 & 1.0 \\\\\n\\end{tabular}",
            None,
            &PaperParseLimits::default(),
        );
        assert_eq!(wide_tbl.tables.len(), 1);
        assert_eq!(wide_tbl.tables[0].headers.len(), 33);

        let deep_parsed = parse_latex_paper(
            "doc_deep",
            &deep_balanced,
            None,
            &PaperParseLimits::default(),
        );
        assert_eq!(deep_parsed.sections.len(), 1);
        assert_eq!(deep_parsed.sections[0].title, "深度学习 αβγ ↓↑±");
    }

    #[test]
    fn parse_latex_paper_is_deterministic_across_repeated_calls() {
        let limits = PaperParseLimits::default();
        let baseline = parse_latex_paper("doc_det", REALISTIC_ML_PAPER, Some("SiftNet"), &limits);
        for _ in 0..8 {
            let repeated =
                parse_latex_paper("doc_det", REALISTIC_ML_PAPER, Some("SiftNet"), &limits);
            assert_eq!(repeated, baseline);
        }
    }

    #[test]
    fn expand_latex_inputs_supports_nesting_auto_tex_dag_and_ignores_comments()
    -> Result<(), Box<dyn Error>> {
        let temp = TempDirGuard::new("expand_ok")?;
        temp.write_rel(
            "main.tex",
            concat!(
                "% \\input{../../etc/passwd}\n",
                "\\\\input{not_a_command}\n",
                "\\input{sections/intro}\n",
                "\\include{sections/shared}\n",
                "\\input{sections/shared.tex}\n",
            ),
        )?;
        temp.write_rel(
            "sections/intro.tex",
            "\\section{Intro}\n% \\include{/etc/shadow}\n\\input{sections/shared}\n",
        )?;
        temp.write_rel("sections/shared.tex", "Shared paragraph 50\\% done.\n")?;

        let expanded = expand_latex_inputs(temp.path(), "main.tex", &PaperParseLimits::default())?;
        assert!(expanded.contains("\\\\input{not_a_command}"));
        assert!(expanded.contains("\\section{Intro}"));
        assert_eq!(expanded.matches("Shared paragraph 50\\% done.").count(), 3);
        assert!(!expanded.contains("/etc/passwd"));
        assert!(!expanded.contains("/etc/shadow"));
        Ok(())
    }

    #[test]
    fn expand_latex_inputs_rejects_cycles_depth_limit_and_byte_budget_overflow()
    -> Result<(), Box<dyn Error>> {
        let cycle_dir = TempDirGuard::new("expand_cycle")?;
        cycle_dir.write_rel("a.tex", "\\input{b}\n")?;
        cycle_dir.write_rel("b.tex", "\\input{a}\n")?;
        let cycle_err =
            expand_latex_inputs(cycle_dir.path(), "a.tex", &PaperParseLimits::default())
                .err()
                .ok_or("expected cyclic input rejection")?;
        assert_eq!(cycle_err.code(), ErrorCode::InvalidInput);
        assert!(matches!(cycle_err, CoreError::InvalidInput(_)));

        let depth_dir = TempDirGuard::new("expand_depth")?;
        for level in 0..9usize {
            let body = format!("L{level}\\input{{f{}}}\n", level + 1);
            depth_dir.write_rel(&format!("f{level}.tex"), &body)?;
        }
        depth_dir.write_rel("f9.tex", "leaf\n")?;
        let ok_at_8 =
            expand_latex_inputs(depth_dir.path(), "f1.tex", &PaperParseLimits::default())?;
        assert!(ok_at_8.contains("leaf"));
        let err_at_9 =
            expand_latex_inputs(depth_dir.path(), "f0.tex", &PaperParseLimits::default())
                .err()
                .ok_or("expected max_depth > 8 rejection")?;
        assert_eq!(err_at_9.code(), ErrorCode::InvalidInput);

        let budget_dir = TempDirGuard::new("expand_budget")?;
        budget_dir.write_rel("main.tex", "\\input{a}\\input{a}\\input{a}\\input{a}")?;
        budget_dir.write_rel("a.tex", &"X".repeat(64))?;
        let tight = PaperParseLimits {
            max_total_bytes: 128,
            ..PaperParseLimits::default()
        };
        let budget_err = expand_latex_inputs(budget_dir.path(), "main.tex", &tight)
            .err()
            .ok_or("expected byte budget overflow rejection")?;
        assert_eq!(budget_err.code(), ErrorCode::InvalidInput);

        let dag_bomb_dir = TempDirGuard::new("expand_dag_bomb")?;
        for level in 0..7usize {
            let next = level + 1;
            dag_bomb_dir.write_rel(
                &format!("d{level}.tex"),
                &format!("\\input{{d{next}}}\\input{{d{next}}}"),
            )?;
        }
        dag_bomb_dir.write_rel("d7.tex", &"Z".repeat(256))?;
        let dag_limits = PaperParseLimits {
            max_total_bytes: 4_096,
            ..PaperParseLimits::default()
        };
        let dag_err = expand_latex_inputs(dag_bomb_dir.path(), "d0.tex", &dag_limits)
            .err()
            .ok_or("expected exponential DAG bomb budget rejection")?;
        assert_eq!(dag_err.code(), ErrorCode::InvalidInput);
        Ok(())
    }

    #[test]
    fn parse_handles_nested_tabular_cells_escaped_braces_and_all_equation_envs() {
        let tex = r#"
\section{Sets \{A, B\} \& Ratios 50\%}
First equation:
\begin{equation}
a = b \label{eq:one}
\end{equation}
Second equation:
\begin{multline*}
c + d \\
= e
\end{multline*}
Third equation:
\begin{gather}
f = g \label{eq:three}
\end{gather}
\begin{tabular}{lcc}
\toprule
Method & \begin{tabular}[c]{@{}c@{}}Top-1\\Acc (\%)\end{tabular} & Val Loss \\
\midrule
Net \& Co & \textbf{91.2}\% & 0.123 \\
\bottomrule
\end{tabular}
"#;
        let parsed = parse_latex_paper("doc_nested", tex, None, &PaperParseLimits::default());
        assert_eq!(parsed.sections.len(), 1);
        assert_eq!(parsed.sections[0].title, "Sets {A, B} & Ratios 50%");
        assert_eq!(parsed.equations.len(), 3);
        assert_eq!(parsed.equations[0].environment, "equation");
        assert_eq!(parsed.equations[0].label.as_deref(), Some("eq:one"));
        assert_eq!(parsed.equations[1].environment, "multline*");
        assert_eq!(parsed.equations[2].environment, "gather");
        assert_eq!(parsed.equations[2].label.as_deref(), Some("eq:three"));
        assert_eq!(parsed.tables.len(), 1);
        assert_eq!(
            parsed.tables[0].headers,
            vec!["Method", "Top-1 Acc (%)", "Val Loss"]
        );
        assert_eq!(parsed.tables[0].rows.len(), 1);
        assert_eq!(parsed.tables[0].rows[0][0], "Net & Co");
        assert_eq!(parsed.claims.len(), 2);
        assert_eq!(parsed.claims[0].method_label, "Net & Co");
        assert_eq!(parsed.claims[0].value, 91.2);
        assert_eq!(parsed.claims[0].unit.as_deref(), Some("%"));
        assert!(parsed.claims[0].is_emphasis);
        assert_eq!(parsed.claims[0].goal, ParsedClaimGoal::Max);
        assert_eq!(parsed.claims[1].value, 0.123);
        assert_eq!(parsed.claims[1].goal, ParsedClaimGoal::Min);
    }

    #[test]
    fn expand_latex_inputs_rejects_path_traversal_absolute_and_directory_targets()
    -> Result<(), Box<dyn Error>> {
        let temp = TempDirGuard::new("expand_traversal")?;
        std::fs::create_dir_all(temp.path().join("subdir"))?;

        temp.write_rel("trav.tex", "\\input{../../etc/passwd}\n")?;
        let err_parent = expand_latex_inputs(temp.path(), "trav.tex", &PaperParseLimits::default())
            .err()
            .ok_or("expected parent traversal rejection")?;
        assert_eq!(err_parent.code(), ErrorCode::PathTraversalDenied);

        temp.write_rel("abs.tex", "\\input{/etc/passwd}\n")?;
        let err_abs = expand_latex_inputs(temp.path(), "abs.tex", &PaperParseLimits::default())
            .err()
            .ok_or("expected absolute path rejection")?;
        assert_eq!(err_abs.code(), ErrorCode::PathTraversalDenied);

        temp.write_rel("drive.tex", "\\input{C:\\Windows\\win.ini}\n")?;
        let err_drive = expand_latex_inputs(temp.path(), "drive.tex", &PaperParseLimits::default())
            .err()
            .ok_or("expected drive prefix rejection")?;
        assert_eq!(err_drive.code(), ErrorCode::PathTraversalDenied);

        temp.write_rel("dir_target.tex", "\\input{subdir}\n")?;
        let err_dir =
            expand_latex_inputs(temp.path(), "dir_target.tex", &PaperParseLimits::default())
                .err()
                .ok_or("expected directory target rejection")?;
        assert_eq!(err_dir.code(), ErrorCode::InvalidInput);

        let err_entry_trav =
            expand_latex_inputs(temp.path(), "../outside.tex", &PaperParseLimits::default())
                .err()
                .ok_or("expected entry traversal rejection")?;
        assert_eq!(err_entry_trav.code(), ErrorCode::PathTraversalDenied);
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn expand_latex_inputs_blocks_windows_ntfs_junction_escape() -> Result<(), Box<dyn Error>> {
        let mut root = TempDirGuard::new("expand_win_junction_root")?;
        let outside = TempDirGuard::new("expand_win_junction_outside")?;
        outside.write_rel("secret.tex", "TOP SECRET OUTSIDE CONTENT\n")?;
        root.write_rel("main.tex", "\\input{linked_dir/secret}\n")?;

        let junction = root.path().join("linked_dir");
        let output = std::process::Command::new("cmd")
            .arg("/C")
            .arg("mklink")
            .arg("/J")
            .arg(&junction)
            .arg(outside.path())
            .output()?;
        assert!(
            output.status.success(),
            "mklink /J failed with status: {}",
            output.status
        );
        root.register_junction(junction);

        let err = expand_latex_inputs(root.path(), "main.tex", &PaperParseLimits::default())
            .err()
            .ok_or("expected Windows NTFS junction escape rejection")?;
        assert_eq!(err.code(), ErrorCode::PathTraversalDenied);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn expand_latex_inputs_blocks_unix_symlink_escape() -> Result<(), Box<dyn Error>> {
        let root = TempDirGuard::new("expand_unix_symlink_root")?;
        let outside = TempDirGuard::new("expand_unix_symlink_outside")?;
        let secret = outside.write_rel("secret.tex", "TOP SECRET OUTSIDE CONTENT\n")?;

        std::os::unix::fs::symlink(&secret, root.path().join("evil_file.tex"))?;
        root.write_rel("main_file.tex", "\\input{evil_file}\n")?;
        let file_err =
            expand_latex_inputs(root.path(), "main_file.tex", &PaperParseLimits::default())
                .err()
                .ok_or("expected Unix file symlink escape rejection")?;
        assert_eq!(file_err.code(), ErrorCode::PathTraversalDenied);

        std::os::unix::fs::symlink(outside.path(), root.path().join("evil_dir"))?;
        root.write_rel("main_dir.tex", "\\input{evil_dir/secret}\n")?;
        let dir_err =
            expand_latex_inputs(root.path(), "main_dir.tex", &PaperParseLimits::default())
                .err()
                .ok_or("expected Unix dir symlink escape rejection")?;
        assert_eq!(dir_err.code(), ErrorCode::PathTraversalDenied);
        Ok(())
    }
}
