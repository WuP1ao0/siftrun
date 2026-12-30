use std::collections::HashSet;

use serde_json::Value;
use siftrun_core::{ExtractedMetric, MetricSpecialValue};

const LOSS_EXPLOSION_THRESHOLD: f64 = 1e6;

#[derive(Debug, Clone, Copy, PartialEq)]
enum ParsedValue {
    Finite { value: f64, is_percent: bool },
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

pub fn extract_metrics(lines: &[String]) -> Vec<ExtractedMetric> {
    let mut results = Vec::new();
    let mut seen_coord_metrics: HashSet<MetricDedupKey> = HashSet::new();
    let mut last_uncoord_key: Option<MetricDedupKey> = None;
    let mut active_table_headers: Option<Vec<String>> = None;
    let mut banner_epoch: Option<i64> = None;

    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            active_table_headers = None;
            continue;
        }

        if let Some(table_metrics) =
            try_parse_table_line(trimmed, &mut active_table_headers, banner_epoch)
        {
            for metric in table_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_key,
                );
            }
            continue;
        }

        active_table_headers = None;

        if let Some(json_metrics) = try_extract_json_line(trimmed, banner_epoch)
            && (!json_metrics.is_empty() || trimmed.starts_with('{'))
        {
            for metric in json_metrics {
                push_deduped(
                    metric,
                    &mut results,
                    &mut seen_coord_metrics,
                    &mut last_uncoord_key,
                );
            }
            continue;
        }

        let (kv_metrics, line_epoch, had_metrics) = extract_kv_line(trimmed, banner_epoch);
        if !had_metrics && let Some(ep) = line_epoch {
            banner_epoch = Some(ep);
        }
        for metric in kv_metrics {
            push_deduped(
                metric,
                &mut results,
                &mut seen_coord_metrics,
                &mut last_uncoord_key,
            );
        }
    }

    results
}

fn push_deduped(
    metric: ExtractedMetric,
    results: &mut Vec<ExtractedMetric>,
    seen_coord_metrics: &mut HashSet<MetricDedupKey>,
    last_uncoord_key: &mut Option<MetricDedupKey>,
) {
    let key = MetricDedupKey {
        name: metric.name.clone(),
        step: metric.step,
        epoch: metric.epoch,
        value_bits: metric.value_f64.map(f64::to_bits),
        special_value: metric.special_value,
        unit: metric.unit.clone(),
        is_anomaly: metric.is_anomaly,
    };

    if metric.step.is_some() || metric.epoch.is_some() {
        if seen_coord_metrics.insert(key) {
            results.push(metric);
        }
    } else if last_uncoord_key.as_ref() != Some(&key) {
        *last_uncoord_key = Some(key);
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
        ParsedValue::Finite { value, is_percent } => {
            let unit = if is_percent {
                Some("%".to_owned())
            } else {
                None
            };
            let is_anomaly = is_exploding_metric(&name, value);
            ExtractedMetric::from_f64(name, step, epoch, value, unit, is_anomaly)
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

fn try_parse_table_line(
    line: &str,
    active_headers: &mut Option<Vec<String>>,
    banner_epoch: Option<i64>,
) -> Option<Vec<ExtractedMetric>> {
    if line.as_bytes().iter().filter(|&&b| b == b'|').count() < 2 {
        return None;
    }

    let cells = split_pipe_cells(line);
    if cells.len() < 2 {
        return None;
    }

    if cells.iter().all(|cell| is_separator_cell(cell)) {
        return Some(Vec::new());
    }

    if let Some(headers) = active_headers.as_ref()
        && cells.len() == headers.len()
    {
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
                if is_step_key(header) {
                    if let Some(ParsedValue::Finite {
                        value,
                        is_percent: false,
                    }) = parsed
                    {
                        row_step = float_to_coord(*value);
                    }
                } else if is_epoch_key(header) {
                    has_epoch_col = true;
                    if let Some(ParsedValue::Finite {
                        value,
                        is_percent: false,
                    }) = parsed
                    {
                        row_epoch = float_to_coord(*value);
                    }
                }
            }

            if !has_epoch_col {
                row_epoch = banner_epoch;
            }

            let mut out = Vec::new();
            for (header, parsed) in headers.iter().zip(parsed_cells) {
                if is_step_key(header) || is_epoch_key(header) || is_ignored_key(header) {
                    continue;
                }
                if let Some(val) = parsed {
                    out.push(build_metric(header.clone(), row_step, row_epoch, val));
                }
            }
            return Some(out);
        }
    }

    if is_valid_table_header_row(&cells) {
        let headers = cells
            .into_iter()
            .map(|c| normalize_table_header(&c))
            .collect();
        *active_headers = Some(headers);
        return Some(Vec::new());
    }

    None
}

fn split_pipe_cells(line: &str) -> Vec<String> {
    let mut slice = line.trim();
    if let Some(stripped) = slice.strip_prefix('|') {
        slice = stripped;
    }
    if let Some(stripped) = slice.strip_suffix('|') {
        slice = stripped;
    }
    slice
        .split('|')
        .map(|cell| cell.trim().to_owned())
        .collect()
}

fn is_separator_cell(cell: &str) -> bool {
    if cell.is_empty() {
        return false;
    }
    let mut has_dash = false;
    for ch in cell.chars() {
        match ch {
            '-' | '=' => has_dash = true,
            ':' | '+' | ' ' => {}
            _ => return false,
        }
    }
    has_dash
}

fn is_valid_table_header_row(cells: &[String]) -> bool {
    if cells.len() < 2 {
        return false;
    }
    for cell in cells {
        if cell.is_empty() || cell.len() > 48 {
            return false;
        }
        if cell.contains('=') || cell.contains(':') {
            return false;
        }
        if parse_metric_value(cell).is_some() {
            return false;
        }
        if !cell.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
            return false;
        }
        if !cell
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ' '))
        {
            return false;
        }
    }
    true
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

    let normalized_nonfinite = replace_bare_nonfinite_json_tokens(slice);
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
                || !(bytes[after_idx].is_ascii_alphanumeric() || bytes[after_idx] == b'_');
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
        if is_step_key(&key_lower) || is_epoch_key(&key_lower) || is_ignored_key(&key_lower) {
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
                            is_percent: false,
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
                            is_percent: true,
                        },
                    ));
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

fn extract_kv_line(
    line: &str,
    banner_epoch: Option<i64>,
) -> (Vec<ExtractedMetric>, Option<i64>, bool) {
    let mut line_step = extract_bare_coord(line, "step");
    let mut line_epoch = extract_bare_coord(line, "epoch");
    let mut raw_pairs: Vec<(String, ParsedValue)> = Vec::new();

    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0;

    while i < n {
        if bytes[i..].starts_with(b"://") {
            i += 3;
            while i < n && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            continue;
        }

        if bytes[i].is_ascii_alphabetic() && is_key_boundary(bytes, i) {
            let key_start = i;
            let mut k_end = i;
            while k_end < n && is_key_char(bytes[k_end]) {
                k_end += 1;
            }
            let key_raw = &line[key_start..k_end];

            let mut sep = k_end;
            while sep < n && matches!(bytes[sep], b' ' | b'\t') {
                sep += 1;
            }

            if sep < n && (bytes[sep] == b'=' || bytes[sep] == b':') {
                let delim = bytes[sep];
                if delim == b':' && bytes[sep..].starts_with(b"://") {
                    i = sep + 3;
                    while i < n && !bytes[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    continue;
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
                if v_start < n {
                    let v_end = scan_value_token_end(bytes, v_start);
                    let val_raw = trim_value_punctuation(&line[v_start..v_end]);
                    let key_lower = key_raw.to_ascii_lowercase();

                    if is_step_key(&key_lower) {
                        if let Some(coord) = parse_coord_token(val_raw) {
                            line_step = Some(coord);
                        }
                        i = v_end;
                        continue;
                    }
                    if is_epoch_key(&key_lower) {
                        if let Some(coord) = parse_coord_token(val_raw) {
                            line_epoch = Some(coord);
                        }
                        i = v_end;
                        continue;
                    }
                    if !is_ignored_key(&key_lower)
                        && let Some(parsed) = parse_metric_value(val_raw)
                    {
                        raw_pairs.push((key_lower, parsed));
                        i = v_end;
                        continue;
                    }
                }
            }
            i = k_end;
            continue;
        }
        i += 1;
    }

    let effective_epoch = line_epoch.or(banner_epoch);
    let had_metrics = !raw_pairs.is_empty();
    let metrics = raw_pairs
        .into_iter()
        .map(|(name, parsed)| build_metric(name, line_step, effective_epoch, parsed))
        .collect();

    (metrics, line_epoch, had_metrics)
}

fn extract_bare_coord(line: &str, keyword: &str) -> Option<i64> {
    let lower = line.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let klen = keyword.len();
    let mut pos = 0;

    while let Some(rel) = lower[pos..].find(keyword) {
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
    parse_strict_finite_f64(head).and_then(float_to_coord)
}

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

fn is_key_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

fn scan_value_token_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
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
    let lower = key.to_ascii_lowercase();
    let exts = [
        ".py", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".sh", ".json", ".toml", ".yaml",
        ".yml", ".log", ".txt", ".md",
    ];
    exts.iter().any(|ext| lower.ends_with(ext))
}

fn looks_like_error_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    lower.ends_with("error") || lower.ends_with("exception")
}

fn parse_metric_value(raw: &str) -> Option<ParsedValue> {
    let token = raw.trim();
    if token.is_empty() {
        return None;
    }
    if let Some(special) = parse_special_float(token) {
        return Some(ParsedValue::Special(special));
    }
    if let Some(without_pct) = token.strip_suffix('%') {
        let val = parse_strict_finite_f64(without_pct)?;
        return Some(ParsedValue::Finite {
            value: val,
            is_percent: true,
        });
    }
    let val = parse_strict_finite_f64(token)?;
    Some(ParsedValue::Finite {
        value: val,
        is_percent: false,
    })
}

fn parse_special_float(token: &str) -> Option<MetricSpecialValue> {
    match token.to_ascii_lowercase().as_str() {
        "nan" | "+nan" | "-nan" => Some(MetricSpecialValue::Nan),
        "inf" | "+inf" | "infinity" | "+infinity" => Some(MetricSpecialValue::PosInf),
        "-inf" | "-infinity" => Some(MetricSpecialValue::NegInf),
        _ => None,
    }
}

fn parse_strict_finite_f64(token: &str) -> Option<f64> {
    let bytes = token.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0;
    if matches!(bytes[i], b'+' | b'-') {
        i += 1;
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
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let mut exp_digits = 0usize;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            exp_digits += 1;
            i += 1;
        }
        if exp_digits == 0 {
            return None;
        }
    }
    if i != bytes.len() {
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

fn is_ignored_key(key: &str) -> bool {
    matches!(
        key,
        "pid"
            | "ppid"
            | "tid"
            | "rank"
            | "local_rank"
            | "world_size"
            | "gpu"
            | "cuda"
            | "cpu"
            | "device"
            | "device_id"
            | "worker"
            | "worker_id"
            | "num_workers"
            | "seed"
            | "port"
            | "host"
            | "http"
            | "https"
            | "file"
            | "line"
            | "col"
            | "column"
            | "exit_code"
            | "returncode"
            | "return_code"
            | "code"
            | "errno"
            | "signal"
            | "status"
            | "schema_version"
            | "config_version"
            | "envelope_version"
            | "timestamp"
            | "ts"
            | "time_ms"
            | "created_at"
            | "updated_at"
            | "total_steps"
            | "max_steps"
            | "total_epochs"
            | "num_epochs"
            | "batch"
            | "batch_idx"
            | "batch_size"
            | "micro_batch_size"
            | "seq"
            | "chunk_id"
            | "exp_id"
            | "workspace_id"
            | "request_id"
            | "id"
            | "split"
            | "stage"
            | "phase"
            | "level"
            | "msg"
            | "message"
            | "event"
            | "event_type"
            | "info"
            | "debug"
            | "warn"
            | "warning"
            | "error"
            | "fatal"
            | "critical"
            | "trace"
            | "notice"
            | "note"
            | "stdout"
            | "stderr"
    )
}
