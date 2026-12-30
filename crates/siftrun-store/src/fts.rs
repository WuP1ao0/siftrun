pub fn escape_fts5_query(raw: &str) -> Option<String> {
    let sanitized: String = raw.chars().filter(|&ch| ch != '\0').collect();
    let terms = extract_query_terms(&sanitized);
    if terms.is_empty() {
        return None;
    }
    let quoted_terms: Vec<String> = terms.iter().map(|term| quote_fts5_term(term)).collect();
    Some(quoted_terms.join(" AND "))
}

fn extract_query_terms(input: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut chars = input.chars().peekable();

    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            continue;
        }
        let term = if ch == '"' {
            read_quoted_phrase(&mut chars)
        } else {
            read_unquoted_token(&mut chars)
        };
        let trimmed = term.trim();
        if !trimmed.is_empty() && trimmed.chars().any(char::is_alphanumeric) {
            terms.push(trimmed.to_owned());
        }
    }

    terms
}

fn read_quoted_phrase(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> String {
    chars.next();
    let mut phrase = String::new();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            if chars.peek() == Some(&'"') {
                chars.next();
                phrase.push('"');
            } else {
                break;
            }
        } else {
            phrase.push(ch);
        }
    }
    phrase
}

fn read_unquoted_token(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> String {
    let mut token = String::new();
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() || ch == '"' {
            break;
        }
        token.push(ch);
        chars.next();
    }
    token
}

fn quote_fts5_term(term: &str) -> String {
    let mut escaped = String::with_capacity(term.len() + 2);
    escaped.push('"');
    for ch in term.chars() {
        if ch == '"' {
            escaped.push('"');
            escaped.push('"');
        } else {
            escaped.push(ch);
        }
    }
    escaped.push('"');
    escaped
}

#[cfg(test)]
mod tests {
    use super::escape_fts5_query;

    #[test]
    fn multiword_queries_join_quoted_terms_with_and() {
        assert_eq!(
            escape_fts5_query("NCCL timeout"),
            Some("\"NCCL\" AND \"timeout\"".to_owned())
        );
        assert_eq!(
            escape_fts5_query("train/loss NaN"),
            Some("\"train/loss\" AND \"NaN\"".to_owned())
        );
        assert_eq!(
            escape_fts5_query("OutOfMemoryError"),
            Some("\"OutOfMemoryError\"".to_owned())
        );
        assert_eq!(
            escape_fts5_query("step-100 /mnt/data/run_1"),
            Some("\"step-100\" AND \"/mnt/data/run_1\"".to_owned())
        );
    }

    #[test]
    fn quoted_phrases_preserve_adjacency_and_escape_internal_quotes() {
        assert_eq!(
            escape_fts5_query("\"CUDA out of memory\""),
            Some("\"CUDA out of memory\"".to_owned())
        );
        assert_eq!(
            escape_fts5_query("NCCL \"timed out\""),
            Some("\"NCCL\" AND \"timed out\"".to_owned())
        );
        assert_eq!(
            escape_fts5_query("\"a \"\"b\"\" c\""),
            Some("\"a \"\"b\"\" c\"".to_owned())
        );
        assert_eq!(
            escape_fts5_query("\"unclosed phrase"),
            Some("\"unclosed phrase\"".to_owned())
        );
        assert_eq!(
            escape_fts5_query("a \"b\" c"),
            Some("\"a\" AND \"b\" AND \"c\"".to_owned())
        );
    }

    #[test]
    fn operators_and_punctuation_are_neutralized_or_dropped() {
        assert_eq!(escape_fts5_query(""), None);
        assert_eq!(escape_fts5_query("   \t\n "), None);
        assert_eq!(escape_fts5_query("***"), None);
        assert_eq!(escape_fts5_query("---"), None);
        assert_eq!(escape_fts5_query("\"\"\""), None);
        assert_eq!(escape_fts5_query("()"), None);
        assert_eq!(
            escape_fts5_query("NOT OR NEAR"),
            Some("\"NOT\" AND \"OR\" AND \"NEAR\"".to_owned())
        );
        assert_eq!(
            escape_fts5_query("col:val ^start *prefix"),
            Some("\"col:val\" AND \"^start\" AND \"*prefix\"".to_owned())
        );
        assert_eq!(
            escape_fts5_query("CUDA AND OR NOT NEAR/3 (("),
            Some("\"CUDA\" AND \"AND\" AND \"OR\" AND \"NOT\" AND \"NEAR/3\"".to_owned())
        );
        assert_eq!(
            escape_fts5_query("loss=NaN \0 trailing"),
            Some("\"loss=NaN\" AND \"trailing\"".to_owned())
        );
    }
}
