pub(crate) fn decode_and_normalize_lines(raw: &[u8]) -> Vec<String> {
    if raw.is_empty() {
        return Vec::new();
    }
    let decoded = String::from_utf8_lossy(raw);
    let mut lines = Vec::new();
    for raw_line in split_raw_lines(&decoded) {
        let stripped = strip_ansi_sequences(raw_line);
        let collapsed = collapse_carriage_returns(&stripped);
        lines.push(collapsed);
    }
    lines
}

pub(crate) fn split_raw_lines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut lines: Vec<&str> = text.split('\n').collect();
    if text.ends_with('\n') {
        let _ = lines.pop();
    }
    for line in &mut lines {
        if let Some(without_cr) = line.strip_suffix('\r') {
            *line = without_cr;
        }
    }
    lines
}

pub fn strip_ansi_sequences(input: &str) -> String {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;

    while i < len {
        let b = bytes[i];
        if b == 0x1B {
            i = skip_escape_sequence(bytes, i);
            continue;
        }
        if b == 0x07 || b == 0x00 {
            i += 1;
            continue;
        }
        if b == 0x08 {
            let _ = out.pop();
            i += 1;
            continue;
        }
        if b < 0x80 {
            out.push(b as char);
            i += 1;
            continue;
        }
        if input.is_char_boundary(i)
            && let Some(ch) = input[i..].chars().next()
        {
            if ch == '\u{009B}' {
                i += ch.len_utf8();
                i = skip_csi_body(bytes, i);
            } else {
                out.push(ch);
                i += ch.len_utf8();
            }
        } else {
            i += 1;
        }
    }

    out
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

pub fn collapse_carriage_returns(line: &str) -> String {
    if !line.contains('\r') {
        return line.to_owned();
    }
    let mut last_non_empty: Option<&str> = None;
    for segment in line.split('\r') {
        if !segment.trim().is_empty() {
            last_non_empty = Some(segment);
        }
    }
    last_non_empty.unwrap_or_default().to_owned()
}
