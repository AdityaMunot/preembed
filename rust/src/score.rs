use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::dedupe::normalize_for_dedupe;
use crate::fasthash::FnvBuildHasher;

/// Tunable scoring parameters. `Default` reproduces the built-in scorer exactly.
#[derive(Debug, Clone)]
pub struct ScoreConfig {
    pub length_weight: f64,
    pub density_weight: f64,
    pub duplicate_weight: f64,
    pub structure_weight: f64,
    /// Duplicate component score for a chunk whose normalized text appears more than once.
    pub duplicate_score: f64,
    pub too_short_below: usize,
    pub too_long_above: usize,
    pub ideal_min: usize,
    pub ideal_max: usize,
    pub low_density_threshold: f64,
    /// Terms (lowercase; use `set_boilerplate_terms`); a chunk is boilerplate when enough of them appear in it.
    pub boilerplate_terms: Vec<String>,
    pub boilerplate_min_matches: usize,
    pub boilerplate_penalty: f64,
    pub duplicate_penalty: f64,
    pub low_density_penalty: f64,
    pub length_penalty: f64,
}

impl ScoreConfig {
    pub fn set_boilerplate_terms<I, S>(&mut self, terms: I)
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        // Distinct terms only, so repeated spellings of one term count as one match.
        let mut distinct: Vec<String> = Vec::new();
        for term in terms {
            let term = term.as_ref().to_lowercase();
            if !distinct.contains(&term) {
                distinct.push(term);
            }
        }
        self.boilerplate_terms = distinct;
    }
}

impl Default for ScoreConfig {
    fn default() -> Self {
        Self {
            length_weight: 0.30,
            density_weight: 0.30,
            duplicate_weight: 0.20,
            structure_weight: 0.20,
            duplicate_score: 0.35,
            too_short_below: 20,
            too_long_above: 900,
            ideal_min: 80,
            ideal_max: 700,
            low_density_threshold: 0.45,
            boilerplate_terms: [
                "home",
                "login",
                "sign in",
                "privacy policy",
                "terms of service",
                "contact",
                "copyright",
            ]
            .map(String::from)
            .to_vec(),
            boilerplate_min_matches: 4,
            boilerplate_penalty: 0.25,
            duplicate_penalty: 0.15,
            low_density_penalty: 0.15,
            length_penalty: 0.05,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScoredChunk {
    pub text: String,
    pub tokens: usize,
    pub score: f64,
    pub warnings: Vec<String>,
}

pub fn score_chunks(chunks: &[String]) -> Vec<ScoredChunk> {
    score_chunks_with(chunks, &ScoreConfig::default())
}

pub fn score_chunks_with(chunks: &[String], config: &ScoreConfig) -> Vec<ScoredChunk> {
    let normalized_cache: Vec<String> = chunks
        .iter()
        .map(|chunk| normalize_for_dedupe(chunk))
        .collect();
    let mut normalized_counts: HashMap<&str, usize, FnvBuildHasher> = HashMap::default();
    for normalized in &normalized_cache {
        *normalized_counts.entry(normalized.as_str()).or_insert(0) += 1;
    }

    chunks
        .iter()
        .zip(normalized_cache.iter())
        .map(|(chunk, normalized)| score_chunk(chunk, normalized, &normalized_counts, config))
        .collect()
}

fn score_chunk(
    chunk: &str,
    normalized: &str,
    normalized_counts: &HashMap<&str, usize, FnvBuildHasher>,
    config: &ScoreConfig,
) -> ScoredChunk {
    let words: Vec<&str> = chunk.split_whitespace().collect();
    let token_count = words.len();
    let mut warnings = Vec::new();

    let length_score = length_score(token_count, config);
    let density_score = information_density_score(&words);
    let structure_score = structure_score(chunk);

    let is_duplicate = normalized_counts.get(normalized).copied().unwrap_or(0) > 1;
    let duplicate_score = if is_duplicate {
        config.duplicate_score
    } else {
        1.0
    };
    let is_boilerplate = looks_like_boilerplate(chunk, config);

    if token_count < config.too_short_below {
        warnings.push("too_short".to_string());
    }
    if token_count > config.too_long_above {
        warnings.push("too_long".to_string());
    }
    if density_score < config.low_density_threshold {
        warnings.push("low_information_density".to_string());
    }
    if is_duplicate {
        warnings.push("duplicate_likelihood".to_string());
    }
    if is_boilerplate {
        warnings.push("boilerplate".to_string());
    }

    let raw_score = length_score * config.length_weight
        + density_score * config.density_weight
        + duplicate_score * config.duplicate_weight
        + structure_score * config.structure_weight;
    let score = ((raw_score - warning_penalty(&warnings, config)).clamp(0.0, 1.0) * 1000.0).round()
        / 1000.0;

    ScoredChunk {
        text: chunk.to_string(),
        tokens: token_count,
        score,
        warnings,
    }
}

fn length_score(token_count: usize, config: &ScoreConfig) -> f64 {
    if token_count == 0 {
        return 0.0;
    }
    if (config.ideal_min..=config.ideal_max).contains(&token_count) {
        return 1.0;
    }
    if token_count < config.ideal_min {
        return (token_count as f64 / config.ideal_min as f64).max(0.2);
    }

    (1.0 - ((token_count - config.ideal_max) as f64 / config.ideal_max as f64)).max(0.2)
}

fn information_density_score(words: &[&str]) -> f64 {
    if words.is_empty() {
        return 0.0;
    }

    let mut unique: HashSet<Cow<str>, FnvBuildHasher> = HashSet::default();
    for word in words {
        unique.insert(lowercase(word));
    }

    let unique_ratio = unique.len() as f64 / words.len() as f64;
    let average_word_length =
        words.iter().map(|word| word.chars().count()).sum::<usize>() as f64 / words.len() as f64;
    let length_factor = (average_word_length / 5.0).min(1.0);

    ((unique_ratio * 0.7) + (length_factor * 0.3)).clamp(0.0, 1.0)
}

/// `word.to_lowercase()`, borrowing when lowering would not change the word.
fn lowercase(word: &str) -> Cow<'_, str> {
    if word.is_ascii() {
        if word.bytes().any(|byte| byte.is_ascii_uppercase()) {
            Cow::Owned(word.to_ascii_lowercase())
        } else {
            Cow::Borrowed(word)
        }
    } else {
        Cow::Owned(word.to_lowercase())
    }
}

fn structure_score(chunk: &str) -> f64 {
    if chunk.contains("```") {
        return 1.0;
    }
    if has_markdown_heading(chunk) {
        return 1.0;
    }
    if has_list_marker(chunk) {
        return 0.85;
    }
    0.75
}

fn has_markdown_heading(chunk: &str) -> bool {
    let mut prev_was_hashes = false;
    for (i, word) in chunk.split_whitespace().enumerate() {
        if i > 0 && prev_was_hashes {
            return true;
        }
        prev_was_hashes = word.starts_with('#') && word.chars().all(|c| c == '#');
    }
    false
}

fn has_list_marker(chunk: &str) -> bool {
    chunk.split_whitespace().any(|word| {
        word == "-"
            || word == "*"
            || (word.ends_with('.')
                && word.len() > 1
                && word[..word.len() - 1].chars().all(|c| c.is_ascii_digit()))
    })
}

fn looks_like_boilerplate(chunk: &str, config: &ScoreConfig) -> bool {
    let normalized = chunk.to_lowercase();
    let matches = config
        .boilerplate_terms
        .iter()
        .filter(|term| normalized.contains(term.as_str()))
        .count();

    matches >= config.boilerplate_min_matches
}

fn warning_penalty(warnings: &[String], config: &ScoreConfig) -> f64 {
    warnings
        .iter()
        .map(|warning| match warning.as_str() {
            "boilerplate" => config.boilerplate_penalty,
            "duplicate_likelihood" => config.duplicate_penalty,
            "low_information_density" => config.low_density_penalty,
            "too_short" | "too_long" => config.length_penalty,
            _ => 0.0,
        })
        .sum()
}

#[cfg(test)]
mod equivalence {
    use super::*;
    use proptest::prelude::*;

    /// Original allocation-heavy implementation of the unique-word ratio.
    fn reference_density(words: &[&str]) -> f64 {
        if words.is_empty() {
            return 0.0;
        }
        let unique: std::collections::HashSet<String> =
            words.iter().map(|w| w.to_lowercase()).collect();
        let unique_ratio = unique.len() as f64 / words.len() as f64;
        let average =
            words.iter().map(|w| w.chars().count()).sum::<usize>() as f64 / words.len() as f64;
        ((unique_ratio * 0.7) + ((average / 5.0).min(1.0) * 0.3)).clamp(0.0, 1.0)
    }

    proptest! {
        #[test]
        fn density_matches_reference(text in "(([A-Za-z]{1,6}|ÄÖÜ|ǅ|İstanbul|straße|ΣΑΣ)[ \n]){0,60}") {
            let words: Vec<&str> = text.split_whitespace().collect();
            prop_assert_eq!(information_density_score(&words), reference_density(&words));
        }

        #[test]
        fn lowercase_matches_std(word in "\\PC{0,12}") {
            prop_assert_eq!(lowercase(&word).into_owned(), word.to_lowercase());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{score_chunks, score_chunks_with, ScoreConfig};

    fn words(count: usize) -> String {
        (0..count)
            .map(|i| format!("distinctword{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    // Expected values come from the scorer before ScoreConfig existed.
    #[test]
    fn default_config_reproduces_pre_config_scores() {
        let boilerplate = "Home Login Contact Privacy Policy Terms of Service Copyright";
        let chunks = vec![
            words(10),
            words(100),
            words(1000),
            "status ".repeat(30),
            boilerplate.to_string(),
            words(30),
            words(30),
        ];
        let expected: [(f64, &[&str]); 7] = [
            (0.66, &["too_short"]),
            (0.95, &[]),
            (0.771, &["too_long"]),
            (0.41, &["low_information_density"]),
            (0.41, &["too_short", "boilerplate"]),
            (0.483, &["duplicate_likelihood"]),
            (0.483, &["duplicate_likelihood"]),
        ];
        for scored in [
            score_chunks(&chunks),
            score_chunks_with(&chunks, &ScoreConfig::default()),
        ] {
            for (got, (score, warnings)) in scored.iter().zip(expected) {
                assert_eq!(got.score, score);
                assert_eq!(got.warnings, warnings);
            }
        }
    }

    #[test]
    fn length_thresholds_drive_warnings() {
        let chunks = [words(30)];
        assert!(score_chunks(&chunks)[0].warnings.is_empty());

        let config = ScoreConfig {
            too_short_below: 50,
            too_long_above: 25,
            ..ScoreConfig::default()
        };
        let warnings = &score_chunks_with(&chunks, &config)[0].warnings;
        assert!(warnings.contains(&"too_short".to_string()));
        assert!(warnings.contains(&"too_long".to_string()));
    }

    #[test]
    fn weights_change_the_blend() {
        let chunks = [words(100)];
        let config = ScoreConfig {
            length_weight: 0.0,
            density_weight: 0.0,
            duplicate_weight: 0.0,
            structure_weight: 1.0,
            ..ScoreConfig::default()
        };
        // No heading, list, or code fence: structure component is 0.75.
        assert_eq!(score_chunks_with(&chunks, &config)[0].score, 0.75);
    }

    #[test]
    fn repeated_boilerplate_terms_count_once() {
        let chunks = [format!("{} home", words(40))];
        let mut config = ScoreConfig::default();
        config.set_boilerplate_terms(["HOME", "home", "Home"]);
        config.boilerplate_min_matches = 2;
        assert!(!score_chunks_with(&chunks, &config)[0]
            .warnings
            .contains(&"boilerplate".to_string()));
    }

    #[test]
    fn duplicate_warning_is_independent_of_component_score() {
        let chunks = [words(100), words(100)];
        let config = ScoreConfig {
            duplicate_score: 1.0,
            ..ScoreConfig::default()
        };
        let scored = score_chunks_with(&chunks, &config);
        assert!(scored[0]
            .warnings
            .contains(&"duplicate_likelihood".to_string()));
        assert!(scored[0].score < 1.0);
    }

    #[test]
    fn custom_boilerplate_terms_are_case_insensitive() {
        let chunks = [format!("{} Alpha BETA", words(40))];
        let mut config = ScoreConfig::default();
        config.set_boilerplate_terms(["ALPHA", "beta"]);
        config.boilerplate_min_matches = 2;
        let warnings = &score_chunks_with(&chunks, &config)[0].warnings;
        assert!(warnings.contains(&"boilerplate".to_string()));
        assert!(!score_chunks(&chunks)[0]
            .warnings
            .contains(&"boilerplate".to_string()));
    }

    #[test]
    fn scores_well_structured_chunk_above_warning_heavy_examples() {
        let scored = score_chunks(&[String::from(
            "# Account Recovery\nAdministrators can rotate recovery tokens after confirming requester identity, reviewing audit logs, recording the approval ticket, and notifying the security team.",
        )]);

        assert!(scored[0].score >= 0.70);
        assert!(scored[0].warnings.is_empty());
    }

    #[test]
    fn penalizes_low_information_repetition() {
        let scored = score_chunks(&[String::from(
            "status status status status status status status status status status status status status status status status status status status status",
        )]);

        assert!(scored[0].score < 0.40);
        assert!(scored[0]
            .warnings
            .contains(&"low_information_density".to_string()));
    }

    #[test]
    fn penalizes_boilerplate_heavily() {
        let scored = score_chunks(&[String::from(
            "Home Login Contact Privacy Policy Terms of Service Copyright Home Login Contact Privacy Policy Terms of Service Copyright",
        )]);

        assert!(scored[0].score < 0.40);
        assert!(scored[0].warnings.contains(&"boilerplate".to_string()));
    }

    #[test]
    fn penalizes_duplicated_chunks() {
        let chunks = vec![
            String::from("This chunk explains account recovery tokens, audit log retention, administrator approval workflows, requester verification steps, and escalation handling."),
            String::from("This chunk explains account recovery tokens, audit log retention, administrator approval workflows, requester verification steps, and escalation handling."),
        ];
        let scored = score_chunks(&chunks);

        assert!(scored[0].score < 0.60);
        assert!(scored[0]
            .warnings
            .contains(&"duplicate_likelihood".to_string()));
    }

    #[test]
    fn code_heavy_chunks_keep_structure_credit() {
        let scored = score_chunks(&[String::from(
            "```python\ndef normalize(items):\n    cleaned = []\n    for item in items:\n        if item:\n            cleaned.append(item.strip().lower())\n    return cleaned\n```\nThe helper normalizes identifiers before duplicate comparison.",
        )]);

        assert!(scored[0].score >= 0.60);
    }
}
