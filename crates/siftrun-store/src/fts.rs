pub fn extract_search_terms(raw: &str) -> Vec<String> {
    let sanitized: String = raw.chars().filter(|&ch| ch != '\0').collect();
    extract_query_terms(&sanitized)
}

pub fn escape_fts5_query(raw: &str) -> Option<String> {
    let terms = extract_search_terms(raw);
    format_fts5_query(&terms)
}

pub(crate) fn format_fts5_query(terms: &[String]) -> Option<String> {
    if terms.is_empty() {
        return None;
    }
    let quoted_terms: Vec<String> = terms.iter().map(|term| quote_fts5_term(term)).collect();
    Some(quoted_terms.join(" AND "))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PartitionedSearchTerms {
    pub(crate) ascii_lower: Vec<String>,
    pub(crate) unicode_lower: Vec<String>,
}

pub(crate) fn partition_search_terms(terms: &[String]) -> PartitionedSearchTerms {
    let mut ascii_lower = Vec::new();
    let mut unicode_lower = Vec::new();
    for term in terms {
        if term.is_ascii() {
            let lowered = term.to_ascii_lowercase();
            if !ascii_lower.contains(&lowered) {
                ascii_lower.push(lowered);
            }
        } else {
            let lowered = term.to_lowercase();
            if !unicode_lower.contains(&lowered) {
                unicode_lower.push(lowered);
            }
        }
    }
    ascii_lower.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    PartitionedSearchTerms {
        ascii_lower,
        unicode_lower,
    }
}

pub(crate) fn is_symbol_carrying_term(term: &str) -> bool {
    term.chars()
        .any(|ch| !ch.is_alphanumeric() && !ch.is_whitespace())
}

pub(crate) fn requires_exact_substring_pushdown(term: &str) -> bool {
    is_symbol_carrying_term(term) || term.chars().any(char::is_whitespace)
}

pub(crate) fn partition_exact_substring_terms(terms: &[String]) -> PartitionedSearchTerms {
    let exact_terms: Vec<String> = terms
        .iter()
        .filter(|term| requires_exact_substring_pushdown(term))
        .cloned()
        .collect();
    let mut partitioned = partition_search_terms(&exact_terms);
    partitioned
        .unicode_lower
        .sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    partitioned
}

#[cfg(test)]
pub(crate) fn partition_symbol_search_terms(terms: &[String]) -> PartitionedSearchTerms {
    let symbol_terms: Vec<String> = terms
        .iter()
        .filter(|term| is_symbol_carrying_term(term))
        .cloned()
        .collect();
    let mut partitioned = partition_search_terms(&symbol_terms);
    partitioned
        .unicode_lower
        .sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    partitioned
}

pub(crate) fn matches_all_lowercase_terms(haystack: &str, lowercase_terms: &[String]) -> bool {
    if lowercase_terms.is_empty() {
        return true;
    }
    let lowered_haystack = haystack.to_lowercase();
    lowercase_terms
        .iter()
        .all(|term| lowered_haystack.contains(term.as_str()))
}

pub(crate) fn matches_all_terms_ignore_ascii_case(haystack: &str, terms: &[String]) -> bool {
    !terms.is_empty()
        && terms
            .iter()
            .all(|term| contains_ignore_ascii_case(haystack, term))
}

pub(crate) fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    let Some((&first, rest)) = needle.as_bytes().split_first() else {
        return true;
    };
    let needle_len = rest.len() + 1;
    let haystack_bytes = haystack.as_bytes();
    if needle_len > haystack_bytes.len() {
        return false;
    }
    let first_lower = first.to_ascii_lowercase();
    let first_upper = first.to_ascii_uppercase();
    haystack_bytes.windows(needle_len).any(|window| {
        window.split_first().is_some_and(|(&head, tail)| {
            (head == first_lower || head == first_upper) && tail.eq_ignore_ascii_case(rest)
        })
    })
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
    use super::{
        escape_fts5_query, extract_search_terms, is_symbol_carrying_term,
        matches_all_lowercase_terms, matches_all_terms_ignore_ascii_case,
        partition_exact_substring_terms, partition_search_terms, partition_symbol_search_terms,
        requires_exact_substring_pushdown,
    };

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

    #[test]
    fn extract_search_terms_and_case_insensitive_substring_match_camelcase() {
        let nccl_terms = extract_search_terms("NCCL timeout");
        assert_eq!(nccl_terms, vec!["NCCL".to_owned(), "timeout".to_owned()]);
        assert!(matches_all_terms_ignore_ascii_case(
            "[rank0] ProcessGroupNCCL watchdog detected communicator timeout",
            &nccl_terms,
        ));
        assert!(matches_all_terms_ignore_ascii_case(
            "[rank0] processgroupnccl watchdog TIMEOUT",
            &nccl_terms,
        ));
        assert!(!matches_all_terms_ignore_ascii_case(
            "[rank0] ProcessGroupNCCL initialized cleanly",
            &nccl_terms,
        ));

        let oom_terms = extract_search_terms("OutOfMemory");
        assert_eq!(oom_terms, vec!["OutOfMemory".to_owned()]);
        assert!(matches_all_terms_ignore_ascii_case(
            "torch.cuda.OutOfMemoryError: tried to allocate 16 GiB",
            &oom_terms,
        ));

        let loader_terms = extract_search_terms("DataLoader");
        assert_eq!(loader_terms, vec!["DataLoader".to_owned()]);
        assert!(matches_all_terms_ignore_ascii_case(
            "RuntimeError: DataLoaderWorker (pid 8812) exited unexpectedly",
            &loader_terms,
        ));

        let phrase_terms = extract_search_terms("\"CUDA out of memory\"");
        assert_eq!(phrase_terms, vec!["CUDA out of memory".to_owned()]);
        assert!(matches_all_terms_ignore_ascii_case(
            "RuntimeError: cuda out of memory at layer 3",
            &phrase_terms,
        ));
        assert!(!matches_all_terms_ignore_ascii_case(
            "CUDA memory ran out of budget",
            &phrase_terms,
        ));

        assert!(extract_search_terms("").is_empty());
        assert!(extract_search_terms("   *** --- ").is_empty());
        assert!(!matches_all_terms_ignore_ascii_case("any log line", &[]));
    }

    #[test]
    fn partition_search_terms_separates_ascii_and_unicode_with_dedup() {
        let terms = extract_search_terms("NCCL timeout nccl 进度 Übung 进度");
        let partitioned = partition_search_terms(&terms);
        assert_eq!(
            partitioned.ascii_lower,
            vec!["timeout".to_owned(), "nccl".to_owned()]
        );
        assert_eq!(
            partitioned.unicode_lower,
            vec!["进度".to_owned(), "übung".to_owned()]
        );
    }

    #[test]
    fn matches_all_lowercase_terms_handles_chinese_and_unicode_case_folding() {
        let unicode_terms = vec!["进度".to_owned(), "übung".to_owned()];
        assert!(matches_all_lowercase_terms(
            "第3轮训练进度达到80% model Übung ok",
            &unicode_terms,
        ));
        assert!(!matches_all_lowercase_terms(
            "第3轮训练进度达到80% without second term",
            &unicode_terms,
        ));
        assert!(matches_all_lowercase_terms("any content", &[]));
    }

    #[test]
    fn symbol_carrying_terms_are_identified_and_partitioned_longest_first() {
        for sym in [
            "C++",
            "g++",
            "c++17",
            "lr=1e-4",
            "error[E0308]",
            "Acc@1",
            "/mnt/data/imagenet-1k",
            "精度=99%",
        ] {
            assert!(is_symbol_carrying_term(sym), "expected symbol term: {sym}");
        }
        for plain in ["NCCL", "timeout", "CUDA out of memory", "进度", "Übung"] {
            assert!(
                !is_symbol_carrying_term(plain),
                "expected plain term: {plain}"
            );
        }

        let terms = extract_search_terms(
            "NCCL C++ lr=1e-4 c++ error[E0308] 精度=99% Übung=1 精度=99% \"CUDA out of memory\"",
        );
        let partitioned = partition_symbol_search_terms(&terms);
        assert_eq!(
            partitioned.ascii_lower,
            vec![
                "error[e0308]".to_owned(),
                "lr=1e-4".to_owned(),
                "c++".to_owned(),
            ]
        );
        assert_eq!(
            partitioned.unicode_lower,
            vec!["精度=99%".to_owned(), "übung=1".to_owned()]
        );
    }

    #[test]
    fn exact_substring_pushdown_covers_symbols_and_quoted_phrases_only() {
        for exact in [
            "out of memory",
            "CUDA out of memory",
            "模型 精度",
            "C++",
            "lr=1e-4",
            "error[E0308]",
            "Acc@1",
        ] {
            assert!(
                requires_exact_substring_pushdown(exact),
                "expected exact pushdown term: {exact}"
            );
        }
        for plain in ["NCCL", "timeout", "进度", "Übung"] {
            assert!(
                !requires_exact_substring_pushdown(plain),
                "expected plain non-pushdown term: {plain}"
            );
        }

        let terms = extract_search_terms(
            "NCCL timeout 进度 Übung \"out of memory\" \"CUDA out of memory\" \"out of memory\" C++ \"模型 精度\" \"Übung 精度\"",
        );
        let partitioned = partition_exact_substring_terms(&terms);
        assert_eq!(
            partitioned.ascii_lower,
            vec![
                "cuda out of memory".to_owned(),
                "out of memory".to_owned(),
                "c++".to_owned(),
            ]
        );
        assert_eq!(
            partitioned.unicode_lower,
            vec!["übung 精度".to_owned(), "模型 精度".to_owned()]
        );
    }
}
