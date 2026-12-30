pub fn escape_fts5_query(raw: &str) -> Option<String> {
    let sanitized: String = raw.chars().filter(|&ch| ch != '\0').collect();
    let trimmed = sanitized.trim();
    if trimmed.is_empty() {
        return None;
    }
    if !trimmed.chars().any(char::is_alphanumeric) {
        return None;
    }
    let mut escaped = String::with_capacity(trimmed.len() + 2);
    escaped.push('"');
    for ch in trimmed.chars() {
        if ch == '"' {
            escaped.push('"');
            escaped.push('"');
        } else {
            escaped.push(ch);
        }
    }
    escaped.push('"');
    Some(escaped)
}
