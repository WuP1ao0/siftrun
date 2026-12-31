use std::borrow::Cow;

pub(crate) fn split_and_normalize_lines(text: &str) -> Vec<Cow<'_, str>> {
    if text.is_empty() {
        return Vec::new();
    }
    let body = text.strip_suffix('\n').unwrap_or(text);
    let estimated = (body.len() / 64).clamp(16, 131_072);
    let mut lines = Vec::with_capacity(estimated);
    for raw_line in body.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        lines.push(normalize_line(line));
    }
    lines
}

fn normalize_line(line: &str) -> Cow<'_, str> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut has_ansi_ctrl = false;
    let mut has_cr = false;
    let mut i = 0;

    while i < len {
        let b = bytes[i];
        if b < 0x20 {
            if b == b'\r' {
                has_cr = true;
            } else if matches!(b, 0x1B | 0x07 | 0x00 | 0x08) {
                has_ansi_ctrl = true;
            }
        } else if b == 0xC2 && i + 1 < len && bytes[i + 1] == 0x9B {
            has_ansi_ctrl = true;
        }
        i += 1;
    }

    if !has_ansi_ctrl && !has_cr {
        return Cow::Borrowed(line);
    }
    if !has_ansi_ctrl {
        return Cow::Borrowed(collapse_carriage_returns_slice(line));
    }
    let stripped = strip_ansi_sequences(line);
    if !has_cr {
        return Cow::Owned(stripped);
    }
    Cow::Owned(collapse_carriage_returns(&stripped))
}

fn needs_ansi_strip(bytes: &[u8]) -> bool {
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        let b = bytes[i];
        if b < 0x20 {
            if matches!(b, 0x1B | 0x07 | 0x00 | 0x08) {
                return true;
            }
        } else if b == 0xC2 && i + 1 < len && bytes[i + 1] == 0x9B {
            return true;
        }
        i += 1;
    }
    false
}

pub fn strip_ansi_sequences(input: &str) -> String {
    let bytes = input.as_bytes();
    if !needs_ansi_strip(bytes) {
        return input.to_owned();
    }

    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;
    let mut span_start = 0;

    while i < len {
        let b = bytes[i];
        if b == 0x1B {
            push_valid_slice(input, span_start, i, &mut out);
            i = skip_escape_sequence(bytes, i);
            span_start = i;
            continue;
        }
        if b == 0x07 || b == 0x00 {
            push_valid_slice(input, span_start, i, &mut out);
            i += 1;
            span_start = i;
            continue;
        }
        if b == 0x08 {
            push_valid_slice(input, span_start, i, &mut out);
            let _ = out.pop();
            i += 1;
            span_start = i;
            continue;
        }
        if b == 0xC2 && i + 1 < len && bytes[i + 1] == 0x9B {
            push_valid_slice(input, span_start, i, &mut out);
            i = skip_csi_body(bytes, i + 2);
            span_start = i;
            continue;
        }
        i += 1;
    }

    push_valid_slice(input, span_start, len, &mut out);
    out
}

fn push_valid_slice(input: &str, start: usize, end: usize, out: &mut String) {
    if start < end && input.is_char_boundary(start) && input.is_char_boundary(end) {
        out.push_str(&input[start..end]);
    }
}

fn skip_escape_sequence(bytes: &[u8], esc_idx: usize) -> usize {
    let len = bytes.len();
    let next_idx = esc_idx + 1;
    if next_idx >= len {
        return len;
    }
    match bytes[next_idx] {
        b'[' => skip_csi_body(bytes, next_idx + 1),
        b']' => skip_st_or_bel_terminated(bytes, next_idx + 1),
        b'P' | b'X' | b'^' | b'_' => skip_st_or_bel_terminated(bytes, next_idx + 1),
        b'(' | b')' | b'*' | b'+' | b'-' | b'.' | b'/' | b'#' | b'%' => {
            if next_idx + 1 < len && (0x20..=0x7E).contains(&bytes[next_idx + 1]) {
                next_idx + 2
            } else {
                next_idx + 1
            }
        }
        0x20..=0x7E => next_idx + 1,
        _ => next_idx,
    }
}

fn skip_csi_body(bytes: &[u8], start: usize) -> usize {
    let len = bytes.len();
    let mut i = start;
    while i < len && (0x30..=0x3F).contains(&bytes[i]) {
        i += 1;
    }
    while i < len && (0x20..=0x2F).contains(&bytes[i]) {
        i += 1;
    }
    if i < len && (0x40..=0x7E).contains(&bytes[i]) {
        i + 1
    } else {
        i
    }
}

fn skip_st_or_bel_terminated(bytes: &[u8], start: usize) -> usize {
    let len = bytes.len();
    let mut i = start;
    while i < len {
        if bytes[i] == 0x07 {
            return i + 1;
        }
        if bytes[i] == 0x1B && i + 1 < len && bytes[i + 1] == b'\\' {
            return i + 2;
        }
        if bytes[i] == b'\n' {
            return i;
        }
        i += 1;
    }
    len
}

fn collapse_carriage_returns_slice(line: &str) -> &str {
    if !line.as_bytes().contains(&b'\r') {
        return line;
    }
    let mut last_non_empty: Option<&str> = None;
    for segment in line.split('\r') {
        if !segment.trim().is_empty() {
            last_non_empty = Some(segment);
        }
    }
    last_non_empty.unwrap_or_default()
}

pub fn collapse_carriage_returns(line: &str) -> String {
    collapse_carriage_returns_slice(line).to_owned()
}
