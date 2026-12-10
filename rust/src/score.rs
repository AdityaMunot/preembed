use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hash, Hasher};

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};

use crate::clean::is_py_space;
use crate::dedupe::{hash128, normalize_for_dedupe};
use crate::fasthash::{FnvBuildHasher, PassThroughHasher};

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

    /// Whether only chunks normalizing to empty text are counted.
    pub fn is_only_empty(&self) -> bool {
        self.only_empty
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

/// Pre-compiled scorer state shared across batches so boilerplate patterns are built once.
pub struct Scorer {
    config: ScoreConfig,
    boilerplate: Boilerplate,
}

impl Scorer {
    pub fn new(config: ScoreConfig) -> Self {
        let boilerplate = Boilerplate::new(&config);
        Self {
            config,
            boilerplate,
        }
    }

    /// Counts a batch of chunks into `duplicates`. Appends one hash per chunk to `keys_out`
    /// when `!duplicates.is_only_empty()`.
    pub fn count_batch<S: AsRef<str>>(
        &self,
        chunks: &[S],
        duplicates: &mut DuplicateCounts,
        keys_out: &mut Vec<u128>,
    ) {
        if duplicates.only_empty {
            for chunk in chunks {
                if let Some(key) = duplicates.key(chunk.as_ref()) {
                    let count = duplicates.counts.entry(key).or_insert(0);
                    *count = count.saturating_add(1);
                }
            }
        } else {
            for chunk in chunks {
                let key = hash128(&normalize_for_dedupe(chunk.as_ref()));
                let count = duplicates.counts.entry(key).or_insert(0);
                *count = count.saturating_add(1);
                keys_out.push(key);
            }
        }
    }

    /// Scores a batch of chunks whose counts are already in `duplicates`.
    /// When `!duplicates.is_only_empty()`, `keys` must have the same length as `chunks`.
    pub fn score_batch<S: AsRef<str>>(
        &self,
        chunks: &[S],
        keys: &[u128],
        duplicates: &DuplicateCounts,
        out: &mut Vec<ScoredChunk>,
    ) {
        let mut unique = UniqueWords::default();
        if duplicates.only_empty {
            for chunk in chunks {
                let chunk = chunk.as_ref();
                let is_duplicate = duplicates
                    .key(chunk)
                    .is_some_and(|key| duplicates.counts.get(&key).copied().unwrap_or(0) > 1);
                out.push(score_chunk(
                    chunk,
                    is_duplicate,
                    &self.boilerplate,
                    &mut unique,
                    &self.config,
                ));
            }
        } else {
            for (chunk, &key) in chunks.iter().zip(keys.iter()) {
                let is_duplicate = duplicates.counts.get(&key).copied().unwrap_or(0) > 1;
                out.push(score_chunk(
                    chunk.as_ref(),
                    is_duplicate,
                    &self.boilerplate,
                    &mut unique,
                    &self.config,
                ));
            }
        }
    }
}

/// Scores with the default config, counting duplicates within `chunks` only.
pub fn score_chunks(chunks: &[String]) -> Vec<ScoredChunk> {
    score_chunks_counted(chunks, &ScoreConfig::default(), &mut DuplicateCounts::new())
}

/// Scores `chunks`, counting duplicates in `duplicates` together with earlier calls.
pub fn score_chunks_counted(
    chunks: &[String],
    config: &ScoreConfig,
    duplicates: &mut DuplicateCounts,
) -> Vec<ScoredChunk> {
    let scorer = Scorer::new(config.clone());
    let mut keys = if duplicates.is_only_empty() {
        Vec::new()
    } else {
        Vec::with_capacity(chunks.len())
    };
    scorer.count_batch(chunks, duplicates, &mut keys);
    let mut out = Vec::with_capacity(chunks.len());
    scorer.score_batch(chunks, &keys, duplicates, &mut out);
    out
}

fn score_chunk<'a>(
    chunk: &'a str,
    is_duplicate: bool,
    boilerplate: &Boilerplate,
    unique: &mut UniqueWords<'a>,
    config: &ScoreConfig,
) -> ScoredChunk {
    let ascii = chunk.is_ascii();
    let stats = if ascii {
        ascii_stats(chunk.as_bytes(), &mut unique.ascii)
    } else {
        word_stats(chunk, &mut unique.text)
    };
    let token_count = stats.tokens;
    let mut warnings = Vec::new();

    let length_score = length_score(token_count, config);
    let density_score = stats.density();
    let structure_score = if stats.code_fence || stats.heading {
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
    let is_boilerplate = boilerplate.matches(chunk, ascii, config.boilerplate_min_matches);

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

    ScoredChunk {
        tokens: token_count,
        python_words: stats.python_words,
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

/// Per-chunk word and structure statistics.
#[derive(Debug, PartialEq)]
struct WordStats {
    tokens: usize,
    /// Words as Python's `str.split()` counts them (it also splits on U+001C..U+001F).
    python_words: usize,
    /// Sum of word lengths in characters.
    chars: usize,
    /// Distinct lowercase words.
    unique: usize,
    /// Whether some word is a list marker: `-`, `*`, or digits followed by `.`.
    list_marker: bool,
    /// Whether the chunk contains "```".
    code_fence: bool,
    /// Whether the chunk has a Markdown heading line (see [`has_markdown_heading`]).
    heading: bool,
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

/// Scratch sets of distinct words, reused across chunks and left empty.
#[derive(Default)]
struct UniqueWords<'a> {
    text: HashSet<Cow<'a, str>, FnvBuildHasher>,
    ascii: HashSet<AsciiWord<'a>, BuildHasherDefault<PassThroughHasher>>,
}

/// An ASCII word compared case-insensitively, keyed by the hash of its lowercase form.
struct AsciiWord<'a> {
    hash: u64,
    bytes: &'a [u8],
}

impl Hash for AsciiWord<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

impl PartialEq for AsciiWord<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.bytes.eq_ignore_ascii_case(other.bytes)
    }
}

impl Eq for AsciiWord<'_> {}

fn is_list_marker(word: &[u8]) -> bool {
    match word {
        [b'-'] | [b'*'] => true,
        [digits @ .., b'.'] if !digits.is_empty() => digits.iter().all(u8::is_ascii_digit),
        _ => false,
    }
}

/// [`word_stats`] for ASCII text in one pass over the bytes.
fn ascii_stats<'a>(
    bytes: &'a [u8],
    unique: &mut HashSet<AsciiWord<'a>, BuildHasherDefault<PassThroughHasher>>,
) -> WordStats {
    // Byte classes: word bytes; whitespace other than '\n' (as `char::is_whitespace`);
    // '\n'; and U+001C..U+001F, which only Python's `str.split()` treats as separators.
    const WORD: u8 = 0;
    const SPACE: u8 = 1;
    const NEWLINE: u8 = 2;
    const PY_SPACE: u8 = 3;
    const CLASS: [u8; 128] = {
        let mut table = [WORD; 128];
        table[b'\t' as usize] = SPACE;
        table[0x0b] = SPACE;
        table[0x0c] = SPACE;
        table[b'\r' as usize] = SPACE;
        table[b' ' as usize] = SPACE;
        table[b'\n' as usize] = NEWLINE;
        let mut byte = 0x1c;
        while byte <= 0x1f {
            table[byte] = PY_SPACE;
            byte += 1;
        }
        table
    };
    // Markdown heading state of the current line: at its start (only whitespace so far),
    // after leading '#'s, after '#'s and whitespace, or anything else.
    #[derive(Clone, Copy, PartialEq)]
    enum Line {
        Start,
        Hashes,
        AfterHashes,
        Other,
    }
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

    let mut stats = WordStats {
        tokens: 0,
        python_words: 0,
        chars: 0,
        unique: 0,
        list_marker: false,
        code_fence: false,
        heading: false,
    };
    unique.clear();
    let mut word_start: Option<usize> = None;
    let mut hash = FNV_OFFSET;
    let mut in_python_word = false;
    let mut line = Line::Start;
    let mut backticks = 0;

    let mut finish_word = |start: usize, end: usize, hash: u64, stats: &mut WordStats| {
        let word = &bytes[start..end];
        stats.tokens += 1;
        stats.chars += word.len();
        stats.list_marker = stats.list_marker || is_list_marker(word);
        // FNV's high bits are weak; the hash set's buckets need them.
        let hash = (hash ^ (hash >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        unique.insert(AsciiWord {
            hash: hash ^ (hash >> 32),
            bytes: word,
        });
    };

    for (position, &byte) in bytes.iter().enumerate() {
        let class = CLASS[usize::from(byte & 0x7f)];
        let space = class == SPACE || class == NEWLINE;
        if space {
            if let Some(start) = word_start.take() {
                finish_word(start, position, hash, &mut stats);
            }
        } else {
            if word_start.is_none() {
                word_start = Some(position);
                hash = FNV_OFFSET;
            }
            hash =
                (hash ^ u64::from(byte.to_ascii_lowercase())).wrapping_mul(0x0000_0100_0000_01b3);
        }
        let python_space = space || class == PY_SPACE;
        stats.python_words += usize::from(!python_space && !in_python_word);
        in_python_word = !python_space;

        if byte == b'`' {
            backticks += 1;
            stats.code_fence |= backticks >= 3;
        } else {
            backticks = 0;
        }
        line = match (line, class, byte) {
            (_, NEWLINE, _) => Line::Start,
            (Line::Start, SPACE, _) => Line::Start,
            (Line::Start | Line::Hashes, _, b'#') => Line::Hashes,
            (Line::Hashes | Line::AfterHashes, SPACE, _) => Line::AfterHashes,
            (Line::AfterHashes, _, _) => {
                stats.heading = true;
                Line::Other
            }
            _ => Line::Other,
        };
    }
    if let Some(start) = word_start {
        finish_word(start, bytes.len(), hash, &mut stats);
    }
    stats.unique = unique.len();
    unique.clear();
    stats
}

/// `unique` is scratch space reused across chunks; it is left empty.
fn word_stats<'a>(chunk: &'a str, unique: &mut HashSet<Cow<'a, str>, FnvBuildHasher>) -> WordStats {
    let mut stats = WordStats {
        tokens: 0,
        python_words: 0,
        chars: 0,
        unique: 0,
        list_marker: false,
        code_fence: chunk.contains("```"),
        heading: has_markdown_heading(chunk),
    };
    unique.clear();
    for word in chunk.split_whitespace() {
        stats.tokens += 1;
        stats.chars += word.chars().count();
        stats.list_marker = stats.list_marker || is_list_marker(word.as_bytes());
        unique.insert(lowercase(word));
    }
    stats.unique = unique.len();
    unique.clear();
    // Python's str.split() also splits on the ASCII separators U+001C..U+001F.
    stats.python_words = if chunk.bytes().any(|byte| (0x1c..=0x1f).contains(&byte)) {
        chunk
            .split(is_py_space)
            .filter(|word| !word.is_empty())
            .count()
    } else {
        stats.tokens
    };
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

    /// `ascii` is `chunk.is_ascii()`.
    fn matches(&self, chunk: &str, ascii: bool, min_matches: usize) -> bool {
        if min_matches == 0 {
            return true;
        }
        let Some(automaton) = &self.automaton else {
            return false;
        };
        let lowered;
        let text = if ascii {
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

    /// Word statistics as computed before the ASCII fast path: one `split_whitespace`
    /// pass plus separate scans for fences, headings and Python separators.
    fn reference_stats(chunk: &str) -> WordStats {
        let mut unique = std::collections::HashSet::new();
        let (mut tokens, mut chars, mut list_marker) = (0, 0, false);
        for word in chunk.split_whitespace() {
            tokens += 1;
            chars += word.chars().count();
            list_marker = list_marker
                || word == "-"
                || word == "*"
                || (word.len() > 1
                    && word.ends_with('.')
                    && word.as_bytes()[..word.len() - 1]
                        .iter()
                        .all(u8::is_ascii_digit));
            unique.insert(word.to_lowercase());
        }
        let python_words = if chunk.bytes().any(|byte| (0x1c..=0x1f).contains(&byte)) {
            chunk
                .split(is_py_space)
                .filter(|word| !word.is_empty())
                .count()
        } else {
            tokens
        };
        let heading = chunk.split('\n').any(|line| {
            let line = line.trim_start();
            if !line.starts_with('#') {
                return false;
            }
            let rest = line.trim_start_matches('#');
            rest.starts_with(char::is_whitespace) && !rest.trim().is_empty()
        });
        WordStats {
            tokens,
            python_words,
            chars,
            unique: unique.len(),
            list_marker,
            code_fence: chunk.contains("```"),
            heading,
        }
    }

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
        fn ascii_stats_match_reference(
            text in "([a-cA-C0-9]{1,4}|[-*.#`]{1,4}|[ \t\n\r\x0b\x0c\x1c-\x1f]{1,2}){0,80}",
        ) {
            let stats = ascii_stats(text.as_bytes(), &mut HashSet::default());
            prop_assert_eq!(stats, reference_stats(&text));
        }

        #[test]
        fn ascii_stats_match_reference_on_printable_text(text in "[ -~\t\n\r\x0b\x0c\x1c-\x1f]{0,300}") {
            let stats = ascii_stats(text.as_bytes(), &mut HashSet::default());
            prop_assert_eq!(stats, reference_stats(&text));
        }

        #[test]
        fn unicode_stats_match_reference(
            text in "([a-cA-C0-9é]{1,4}|ǅ|İ|ΣΑΣ|\u{a0}|\u{2003}|\u{85}|[-*.#`]{1,4}|[ \t\n\r\x1c-\x1f]{1,2}){0,60}",
        ) {
            let stats = word_stats(&text, &mut HashSet::default());
            prop_assert_eq!(stats, reference_stats(&text));
        }

        #[test]
        fn lowercase_matches_std(word in "\\PC{0,12}") {
            prop_assert_eq!(lowercase(&word).into_owned(), word.to_lowercase());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{score_chunks, score_chunks_counted, DuplicateCounts, ScoreConfig, ScoredChunk};

    fn score_chunks_with(chunks: &[String], config: &ScoreConfig) -> Vec<ScoredChunk> {
        score_chunks_counted(chunks, config, &mut DuplicateCounts::new())
    }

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
        let flagged = |scored: Vec<ScoredChunk>| -> Vec<bool> {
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
