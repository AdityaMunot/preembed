use regex::Regex;

/// A compiled cleaning rule: regex pattern → replacement string.
#[derive(Debug, Clone)]
pub struct CleanRule {
    pub pattern: Regex,
    pub replacement: String,
}

/// A compiled scoring rule: regex pattern → weight adjustment.
#[derive(Debug, Clone)]
pub struct ScoreRule {
    pub pattern: Regex,
    pub weight: f64,
}

/// Apply all cleaning rules to text. Returns cleaned text.
pub fn apply_clean_rules(text: &str, rules: &[CleanRule]) -> String {
    let mut result = text.to_string();
    for rule in rules {
        result = rule.pattern.replace_all(&result, rule.replacement.as_str()).into_owned();
    }
    result
}

/// Compute score adjustment from scoring rules. Returns total weight adjustment.
pub fn apply_score_rules(text: &str, rules: &[ScoreRule]) -> f64 {
    let mut adjustment = 0.0;
    for rule in rules {
        if rule.pattern.is_match(text) {
            adjustment += rule.weight;
        }
    }
    adjustment
}

/// Compile a regex pattern, returning an error message if invalid.
pub fn compile_pattern(pattern: &str) -> Result<Regex, String> {
    Regex::new(pattern).map_err(|e| format!("invalid regex '{}': {}", pattern, e))
}
