use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};

use crate::clean::is_py_space;
use crate::dedupe::{hash128, normalize_for_dedupe};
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

#[derive(Debug, Clone, PartialEq)]
pub struct ScoredChunk {
    /// Whitespace-separated words (`str::split_whitespace`).
    pub tokens: usize,
    /// Words as Python's `str.split()` counts them (it also splits on U+001C..U+001F).
    pub python_words: usize,
    pub score: f64,
    pub warnings: Vec<&'static str>,
}

/// Counts of normalized chunk texts behind the `duplicate_likelihood` warning. Reusing one
/// across calls flags chunks that repeat a chunk scored in an earlier call (streamed
/// batches); chunks of earlier calls are not revisited.
#[derive(Debug, Default)]
pub struct DuplicateCounts {
    /// Saturating: only whether a text occurs more than once matters.
    counts: HashMap<u128, u8, FnvBuildHasher>,
    only_empty: bool,
}

impl DuplicateCounts {
    /// Counts every chunk's normalized text.
    pub fn new() -> Self {
        Self::default()
    }

    /// For chunks already deduped by a normalized-text index: such chunks can only repeat
    /// when they normalize to empty text (which dedupe does not key), so only those are
    /// counted and the normalization of every other chunk is skipped.
    pub fn only_empty() -> Self {
        Self {
            only_empty: true,
            ..Self::default()
        }
    }

    fn key(&self, chunk: &str) -> Option<u128> {
        if self.only_empty {
            // Any ASCII word character survives normalization.
            if chunk
                .bytes()
                .any(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
            {
                return None;
            }
            let normalized = normalize_for_dedupe(chunk);
            return normalized.is_empty().then(|| hash128(&normalized));
        }
        Some(hash128(&normalize_for_dedupe(chunk)))
    }
}

pub fn score_chunks(chunks: &[String]) -> Vec<ScoredChunk> {
    score_chunks_with(chunks, &ScoreConfig::default())
}

pub fn score_chunks_with(chunks: &[String], config: &ScoreConfig) -> Vec<ScoredChunk> {
    score_chunks_counted(chunks, config, &mut DuplicateCounts::new())
}

/// [`score_chunks_with`], counting duplicates in `duplicates` together with earlier calls.
pub fn score_chunks_counted(
    chunks: &[String],
    config: &ScoreConfig,
    duplicates: &mut DuplicateCounts,
) -> Vec<ScoredChunk> {
    let keys: Vec<Option<u128>> = chunks.iter().map(|chunk| duplicates.key(chunk)).collect();
    for key in keys.iter().flatten() {
        let count = duplicates.counts.entry(*key).or_insert(0);
        *count = count.saturating_add(1);
    }
    let boilerplate = Boilerplate::new(config);
    let mut unique = HashSet::default();
    chunks
        .iter()
        .zip(keys)
        .map(|(chunk, key)| {
            let is_duplicate = key.is_some_and(|key| duplicates.counts[&key] > 1);
            score_chunk(chunk, is_duplicate, &boilerplate, &mut unique, config)
        })
        .collect()
}

fn score_chunk<'a>(
    chunk: &'a str,
    is_duplicate: bool,
    boilerplate: &Boilerplate,
    unique: &mut HashSet<Cow<'a, str>, FnvBuildHasher>,
    config: &ScoreConfig,
) -> ScoredChunk {
    let stats = word_stats(chunk, unique);
    let token_count = stats.tokens;
    let mut warnings = Vec::new();

    let length_score = length_score(token_count, config);
    let density_score = stats.density();
    let structure_score = if chunk.contains("```") || has_markdown_heading(chunk) {
        1.0
    } else if stats.list_marker {
        0.85
    } else {
        0.75
    };

    let duplicate_score = if is_duplicate {
        config.duplicate_score
    } else {
        1.0
    };
    let is_boilerplate = boilerplate.matches(chunk, config.boilerplate_min_matches);

    if token_count < config.too_short_below {
        warnings.push("too_short");
    }
    if token_count > config.too_long_above {
        warnings.push("too_long");
    }
    if density_score < config.low_density_threshold {
        warnings.push("low_information_density");
    }
    if is_duplicate {
        warnings.push("duplicate_likelihood");
    }
    if is_boilerplate {
        warnings.push("boilerplate");
    }

    let raw_score = length_score * config.length_weight
        + density_score * config.density_weight
        + duplicate_score * config.duplicate_weight
        + structure_score * config.structure_weight;
    let score = ((raw_score - warning_penalty(&warnings, config)).clamp(0.0, 1.0) * 1000.0).round()
        / 1000.0;

    // Python's str.split() also splits on the ASCII separators U+001C..U+001F.
    let python_words = if chunk.bytes().any(|byte| (0x1c..=0x1f).contains(&byte)) {
        chunk
            .split(is_py_space)
            .filter(|word| !word.is_empty())
            .count()
    } else {
        token_count
    };

    ScoredChunk {
        tokens: token_count,
        python_words,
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

/// Per-chunk word statistics, gathered in one pass over the whitespace-separated words.
struct WordStats {
    tokens: usize,
    /// Sum of word lengths in characters.
    chars: usize,
    /// Distinct lowercase words.
    unique: usize,
    /// Whether some word is a list marker: `-`, `*`, or digits followed by `.`.
    list_marker: bool,
}

impl WordStats {
    /// Information density: 70% distinct-word ratio, 30% average word length (5+ chars
    /// counts fully).
    fn density(&self) -> f64 {
        if self.tokens == 0 {
            return 0.0;
        }
        let unique_ratio = self.unique as f64 / self.tokens as f64;
        let length_factor = (self.chars as f64 / self.tokens as f64 / 5.0).min(1.0);
        ((unique_ratio * 0.7) + (length_factor * 0.3)).clamp(0.0, 1.0)
    }
}

/// `unique` is scratch space reused across chunks; it is left empty.
fn word_stats<'a>(chunk: &'a str, unique: &mut HashSet<Cow<'a, str>, FnvBuildHasher>) -> WordStats {
    let ascii = chunk.is_ascii();
    let mut stats = WordStats {
        tokens: 0,
        chars: 0,
        unique: 0,
        list_marker: false,
    };
    unique.clear();
    for word in chunk.split_whitespace() {
        stats.tokens += 1;
        stats.chars += if ascii {
            word.len()
        } else {
            word.chars().count()
        };
        stats.list_marker = stats.list_marker
            || word == "-"
            || word == "*"
            || (word.len() > 1
                && word.ends_with('.')
                && word.as_bytes()[..word.len() - 1]
                    .iter()
                    .all(u8::is_ascii_digit));
        unique.insert(lowercase(word));
    }
    stats.unique = unique.len();
    unique.clear();
    stats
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

/// Whether a line starts with a Markdown heading marker: a word of only `#` followed by
/// more text on the same line. A `#` later in a line (`issue # 5`) is not a heading.
fn has_markdown_heading(chunk: &str) -> bool {
    chunk.split('\n').any(|line| {
        let line = line.trim_start();
        if !line.starts_with('#') {
            return false;
        }
        let rest = line.trim_start_matches('#');
        rest.starts_with(char::is_whitespace) && !rest.trim().is_empty()
    })
}

/// Boilerplate terms, matched in one pass over the lowercase chunk. A term counts only as
/// whole words: `home` matches "Home page" but not "homework".
struct Boilerplate {
    automaton: Option<AhoCorasick>,
    /// Whether each term starts / ends with a word character, so needs a boundary there.
    edges: Vec<(bool, bool)>,
}

impl Boilerplate {
    fn new(config: &ScoreConfig) -> Self {
        let terms = &config.boilerplate_terms;
        let edges = terms
            .iter()
            .map(|term| {
                (
                    term.chars().next().is_some_and(is_word_char),
                    term.chars().next_back().is_some_and(is_word_char),
                )
            })
            .collect();
        // Terms are lowercase (see `set_boilerplate_terms`), so ASCII case-insensitive
        // search on an ASCII chunk equals searching its lowercase form.
        let automaton = AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(terms)
            .ok();
        Self { automaton, edges }
    }

    fn matches(&self, chunk: &str, min_matches: usize) -> bool {
        if min_matches == 0 {
            return true;
        }
        let Some(automaton) = &self.automaton else {
            return false;
        };
        let lowered;
        let text = if chunk.is_ascii() {
            chunk
        } else {
            lowered = chunk.to_lowercase();
            lowered.as_str()
        };
        let mut found = vec![false; self.edges.len()];
        let mut count = 0;
        for hit in automaton.find_overlapping_iter(text) {
            let term = hit.pattern().as_usize();
            if found[term] {
                continue;
            }
            let (start_word, end_word) = self.edges[term];
            let before = text[..hit.start()].chars().next_back();
            let after = text[hit.end()..].chars().next();
            if (start_word && before.is_some_and(is_word_char))
                || (end_word && after.is_some_and(is_word_char))
            {
                continue;
            }
            found[term] = true;
            count += 1;
            if count >= min_matches {
                return true;
            }
        }
        false
    }
}

fn is_word_char(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

fn warning_penalty(warnings: &[&str], config: &ScoreConfig) -> f64 {
    warnings
        .iter()
        .map(|warning| match *warning {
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

    /// Original allocation-heavy implementation of the information density.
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
            let stats = word_stats(&text, &mut HashSet::default());
            prop_assert_eq!(stats.density(), reference_density(&words));
        }

        #[test]
        fn lowercase_matches_std(word in "\\PC{0,12}") {
            prop_assert_eq!(lowercase(&word).into_owned(), word.to_lowercase());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        score_chunks, score_chunks_counted, score_chunks_with, DuplicateCounts, ScoreConfig,
    };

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
        assert!(warnings.contains(&"too_short"));
        assert!(warnings.contains(&"too_long"));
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
            .contains(&"boilerplate"));
    }

    #[test]
    fn duplicate_warning_is_independent_of_component_score() {
        let chunks = [words(100), words(100)];
        let config = ScoreConfig {
            duplicate_score: 1.0,
            ..ScoreConfig::default()
        };
        let scored = score_chunks_with(&chunks, &config);
        assert!(scored[0].warnings.contains(&"duplicate_likelihood"));
        assert!(scored[0].score < 1.0);
    }

    #[test]
    fn custom_boilerplate_terms_are_case_insensitive() {
        let chunks = [format!("{} Alpha BETA", words(40))];
        let mut config = ScoreConfig::default();
        config.set_boilerplate_terms(["ALPHA", "beta"]);
        config.boilerplate_min_matches = 2;
        let warnings = &score_chunks_with(&chunks, &config)[0].warnings;
        assert!(warnings.contains(&"boilerplate"));
        assert!(!score_chunks(&chunks)[0].warnings.contains(&"boilerplate"));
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
        assert!(scored[0].warnings.contains(&"low_information_density"));
    }

    #[test]
    fn penalizes_boilerplate_heavily() {
        let scored = score_chunks(&[String::from(
            "Home Login Contact Privacy Policy Terms of Service Copyright Home Login Contact Privacy Policy Terms of Service Copyright",
        )]);

        assert!(scored[0].score < 0.40);
        assert!(scored[0].warnings.contains(&"boilerplate"));
    }

    #[test]
    fn penalizes_duplicated_chunks() {
        let chunks = vec![
            String::from("This chunk explains account recovery tokens, audit log retention, administrator approval workflows, requester verification steps, and escalation handling."),
            String::from("This chunk explains account recovery tokens, audit log retention, administrator approval workflows, requester verification steps, and escalation handling."),
        ];
        let scored = score_chunks(&chunks);

        assert!(scored[0].score < 0.60);
        assert!(scored[0].warnings.contains(&"duplicate_likelihood"));
    }

    #[test]
    fn code_heavy_chunks_keep_structure_credit() {
        let scored = score_chunks(&[String::from(
            "```python\ndef normalize(items):\n    cleaned = []\n    for item in items:\n        if item:\n            cleaned.append(item.strip().lower())\n    return cleaned\n```\nThe helper normalizes identifiers before duplicate comparison.",
        )]);

        assert!(scored[0].score >= 0.60);
    }

    #[test]
    fn boilerplate_terms_match_whole_words_only() {
        let filler = words(40);
        let inside_words = format!("{filler} homework logins contacts copyrighted");
        let whole_words = format!("{filler} Home | Login | Contact | Copyright");
        let scored = score_chunks(&[inside_words, whole_words]);
        assert!(!scored[0].warnings.contains(&"boilerplate"));
        assert!(scored[1].warnings.contains(&"boilerplate"));
    }

    #[test]
    fn multi_word_and_non_ascii_terms_respect_boundaries() {
        let mut config = ScoreConfig::default();
        config.set_boilerplate_terms(["sign in", "über"]);
        config.boilerplate_min_matches = 2;
        let chunks = [
            format!("{} Sign in über", words(40)),
            format!("{} sign inside überall", words(40)),
        ];
        let scored = score_chunks_with(&chunks, &config);
        assert!(scored[0].warnings.contains(&"boilerplate"));
        assert!(!scored[1].warnings.contains(&"boilerplate"));
    }

    #[test]
    fn heading_needs_hashes_at_line_start() {
        let config = ScoreConfig {
            length_weight: 0.0,
            density_weight: 0.0,
            duplicate_weight: 0.0,
            structure_weight: 1.0,
            ..ScoreConfig::default()
        };
        let chunks = [
            format!("{} issue # 5 is fixed", words(30)),
            format!("{}\n  ## Setup steps\nmore", words(30)),
        ];
        let scored = score_chunks_with(&chunks, &config);
        assert_eq!(scored[0].score, 0.75);
        assert_eq!(scored[1].score, 1.0);
    }

    #[test]
    fn shared_counts_flag_repeats_of_earlier_calls() {
        let config = ScoreConfig::default();
        let mut counts = DuplicateCounts::new();
        let first = score_chunks_counted(&[words(30)], &config, &mut counts);
        let second = score_chunks_counted(&[words(31), words(30)], &config, &mut counts);
        assert!(first[0].warnings.is_empty());
        assert!(second[0].warnings.is_empty());
        assert_eq!(second[1].warnings, ["duplicate_likelihood"]);
    }

    #[test]
    fn only_empty_counts_chunks_without_words() {
        let config = ScoreConfig {
            too_short_below: 0,
            low_density_threshold: 0.0,
            ..ScoreConfig::default()
        };
        let chunks = ["---", "***", "same text", "same text", "ÄÖ"].map(String::from);
        let flagged = |scored: Vec<super::ScoredChunk>| -> Vec<bool> {
            scored
                .iter()
                .map(|c| c.warnings.contains(&"duplicate_likelihood"))
                .collect()
        };
        let all = score_chunks_counted(&chunks, &config, &mut DuplicateCounts::new());
        let empty = score_chunks_counted(&chunks, &config, &mut DuplicateCounts::only_empty());
        assert_eq!(flagged(all), [true, true, true, true, false]);
        assert_eq!(flagged(empty), [true, true, false, false, false]);
    }

    #[test]
    fn duplicate_counts_saturate_across_many_calls() {
        let config = ScoreConfig::default();
        let mut counts = DuplicateCounts::new();
        let chunk = [words(30)];
        for _ in 0..300 {
            score_chunks_counted(&chunk, &config, &mut counts);
        }
        let last = score_chunks_counted(&chunk, &config, &mut counts);
        assert_eq!(last[0].warnings, ["duplicate_likelihood"]);
    }
}
