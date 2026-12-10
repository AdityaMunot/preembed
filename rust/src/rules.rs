use std::borrow::Cow;

use regex::{Regex, RegexSet};

/// A compiled cleaning rule: matches of `pattern` are replaced with `replacement`.
#[derive(Debug, Clone)]
pub struct CleanRule {
    pub pattern: Regex,
    pub replacement: String,
}

/// Apply cleaning rules in registration order. Borrows `text` when no rule matches.
pub fn apply_clean_rules<'a>(text: &'a str, rules: &[CleanRule]) -> Cow<'a, str> {
    let mut result = Cow::Borrowed(text);
    for rule in rules {
        if let Cow::Owned(replaced) = rule.pattern.replace_all(&result, rule.replacement.as_str()) {
            result = Cow::Owned(replaced);
        }
    }
    result
}

/// Indices of the patterns in `set` that match `text`, in ascending order.
pub fn matching_rules(text: &str, set: &RegexSet) -> Vec<usize> {
    set.matches(text).into_iter().collect()
}

/// Compile a regex pattern, returning an error message if invalid.
pub fn compile_pattern(pattern: &str) -> Result<Regex, String> {
    Regex::new(pattern).map_err(|e| format!("invalid regex '{}': {}", pattern, e))
}

/// Compile patterns into a set, reporting the first invalid pattern by name.
pub fn compile_pattern_set(patterns: &[String]) -> Result<RegexSet, String> {
    for pattern in patterns {
        compile_pattern(pattern)?;
    }
    RegexSet::new(patterns).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_rules_apply_in_order_with_capture_groups() {
        let rules = vec![
            CleanRule {
                pattern: compile_pattern(r"Page \d+ of \d+").unwrap(),
                replacement: String::new(),
            },
            CleanRule {
                pattern: compile_pattern(r"(\w+)@example\.com").unwrap(),
                replacement: "$1@redacted".into(),
            },
        ];

        assert_eq!(
            apply_clean_rules("Page 2 of 9 mail bob@example.com", &rules),
            " mail bob@redacted"
        );
    }

    #[test]
    fn unchanged_text_is_borrowed() {
        let rules = vec![CleanRule {
            pattern: compile_pattern(r"Page \d+").unwrap(),
            replacement: String::new(),
        }];

        assert!(matches!(
            apply_clean_rules("no page numbers", &rules),
            Cow::Borrowed("no page numbers")
        ));
        assert!(matches!(apply_clean_rules("Page 2", &rules), Cow::Owned(_)));
    }

    #[test]
    fn matching_rules_reports_all_matching_indices() {
        let set = compile_pattern_set(&["(?i)impressum".into(), "cookie".into(), "nomatch".into()])
            .unwrap();

        assert_eq!(
            matching_rules("Impressum and cookie banner", &set),
            vec![0, 1]
        );
    }

    #[test]
    fn invalid_pattern_is_named_in_error() {
        let error = compile_pattern_set(&["ok".into(), "(".into()]).unwrap_err();

        assert!(error.contains("invalid regex '('"));
    }
}
