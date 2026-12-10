pub mod chunk;
pub mod clean;
pub mod dedupe;
pub mod error;
mod fasthash;
pub mod rules;
pub mod score;

use std::borrow::Cow;

use error::PreembedError;
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyDict, PyList, PyString};

/// Chunks borrowed per GIL-free Rust batch in list-taking bindings.
const FFI_BATCH_SIZE: usize = 512;

#[pyfunction]
fn normalize_whitespace(py: Python<'_>, text: &str) -> String {
    py.detach(|| clean::normalize_whitespace(text))
}

#[pyfunction]
fn clean_text(py: Python<'_>, text: &str) -> String {
    py.detach(|| clean::clean_text(text))
}

#[pyfunction]
fn normalize_structure(py: Python<'_>, text: &str) -> String {
    py.detach(|| clean::normalize_structure(text))
}

#[pyfunction]
fn clean_text_structured(py: Python<'_>, text: &str) -> String {
    py.detach(|| clean::clean_text_structured(text))
}

fn validate_chunk_config(chunk_size: usize, overlap: usize) -> PyResult<()> {
    if chunk_size == 0 {
        return Err(PreembedError::InvalidConfig {
            field: "chunk_size".into(),
            message: "must be greater than 0".into(),
        }
        .into());
    }
    if overlap >= chunk_size {
        return Err(PreembedError::InvalidConfig {
            field: "overlap".into(),
            message: format!("overlap ({overlap}) must be smaller than chunk_size ({chunk_size})"),
        }
        .into());
    }
    Ok(())
}

/// `(content start, content end, language)` of each fenced code block, in code points.
#[pyfunction]
fn code_blocks(py: Python<'_>, text: &str) -> Vec<(usize, usize, String)> {
    py.detach(|| clean::code_blocks(text))
}

/// Chunk boundaries as Python (code point) offsets into `text`.
#[pyfunction]
#[pyo3(signature = (text, chunk_size, overlap, preserve_headings, semantic=false))]
fn chunk_text_spans(
    py: Python<'_>,
    text: &str,
    chunk_size: usize,
    overlap: usize,
    preserve_headings: bool,
    semantic: bool,
) -> PyResult<Vec<(usize, usize)>> {
    validate_chunk_config(chunk_size, overlap)?;
    Ok(py.detach(|| {
        let spans = if semantic {
            chunk::semantic_chunk_spans(text, chunk_size, overlap, preserve_headings)
        } else {
            chunk::chunk_spans(text, chunk_size, overlap, preserve_headings)
        };
        code_point_spans(text, spans)
    }))
}

fn code_point_spans(text: &str, spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if text.is_ascii() {
        return spans;
    }
    // Code point offset of every distinct boundary, counting only the text between
    // consecutive boundaries (`chars().count()` is fast on long runs).
    let mut boundaries: Vec<usize> = spans
        .iter()
        .flat_map(|&(start, end)| [start, end])
        .collect();
    boundaries.sort_unstable();
    boundaries.dedup();
    let (mut previous, mut count) = (0, 0);
    let code_points: Vec<usize> = boundaries
        .iter()
        .map(|&boundary| {
            count += text[previous..boundary].chars().count();
            previous = boundary;
            count
        })
        .collect();
    let code_point = |byte: usize| code_points[boundaries.partition_point(|&b| b < byte)];
    spans
        .into_iter()
        .map(|(start, end)| (code_point(start), code_point(end)))
        .collect()
}

/// Returned chunks are the caller's string objects, not copies.
#[pyfunction]
fn dedupe_chunks<'py>(
    py: Python<'py>,
    chunks: Vec<Bound<'py, PyString>>,
    near_duplicate_threshold: f64,
    exact: bool,
    normalized: bool,
    near_duplicates: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if !(0.0..=1.0).contains(&near_duplicate_threshold) {
        return Err(PreembedError::InvalidConfig {
            field: "near_duplicate_threshold".into(),
            message: format!("must be between 0 and 1, got {near_duplicate_threshold}"),
        }
        .into());
    }
    // Borrows each string's UTF-8 buffer (cached by CPython), so no chunk is copied.
    let texts = chunks
        .iter()
        .map(|chunk| chunk.to_str())
        .collect::<PyResult<Vec<&str>>>()?;
    let result = py
        .detach(|| {
            dedupe::dedupe_chunks_with_config(
                &texts,
                dedupe::DedupeConfig {
                    near_duplicate_threshold,
                    exact,
                    normalized,
                    near_duplicates,
                },
            )
        })
        .map_err(|error| PyOverflowError::new_err(error.to_string()))?;
    let output = PyDict::new(py);

    output.set_item(
        "retained_chunks",
        PyList::new(py, result.retained_indices.iter().map(|&i| &chunks[i]))?,
    )?;
    output.set_item("retained_indices", &result.retained_indices)?;
    output.set_item(
        "removed_chunks",
        PyList::new(py, result.duplicates.iter().map(|m| &chunks[m.index]))?,
    )?;
    let duplicate_count = result.duplicates.len();
    output.set_item("duplicate_count", duplicate_count)?;
    let duplicate_ratio = if chunks.is_empty() {
        0.0
    } else {
        duplicate_count as f64 / chunks.len() as f64
    };
    output.set_item("duplicate_ratio", duplicate_ratio)?;

    let groups = PyList::empty(py);
    for group in &result.duplicate_groups {
        let item = PyDict::new(py);
        item.set_item("retained_index", group.retained_index)?;
        item.set_item("retained_chunk", &chunks[group.retained_index])?;
        let duplicates = group
            .duplicates
            .iter()
            .map(|&position| duplicate_to_py(py, &chunks, &result.duplicates[position]));
        item.set_item("duplicates", collect_list(py, duplicates)?)?;
        groups.append(item)?;
    }
    output.set_item("duplicate_groups", groups)?;
    let metadata = result
        .duplicates
        .iter()
        .map(|duplicate| duplicate_to_py(py, &chunks, duplicate));
    output.set_item("duplicate_metadata", collect_list(py, metadata)?)?;

    Ok(output)
}

fn collect_list<'py>(
    py: Python<'py>,
    items: impl Iterator<Item = PyResult<Bound<'py, PyDict>>>,
) -> PyResult<Bound<'py, PyList>> {
    let output = PyList::empty(py);
    for item in items {
        output.append(item?)?;
    }
    Ok(output)
}

/// A fresh dict per call, so the group and metadata entries stay independent objects.
fn duplicate_to_py<'py>(
    py: Python<'py>,
    strings: &[Bound<'py, PyString>],
    duplicate: &dedupe::DuplicateMetadata,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("index", duplicate.index)?;
    item.set_item("chunk", &strings[duplicate.index])?;
    item.set_item("retained_index", duplicate.retained_index)?;
    item.set_item("retained_chunk", &strings[duplicate.retained_index])?;
    item.set_item("kind", duplicate.kind)?;
    item.set_item("similarity", duplicate.similarity)?;
    Ok(item)
}

/// Scoring parameters as passed from Python (a dict keyed by `ScoreConfig` field names).
#[derive(FromPyObject)]
struct ScoreParams {
    #[pyo3(item)]
    length_weight: f64,
    #[pyo3(item)]
    density_weight: f64,
    #[pyo3(item)]
    duplicate_weight: f64,
    #[pyo3(item)]
    structure_weight: f64,
    #[pyo3(item)]
    duplicate_score: f64,
    #[pyo3(item)]
    too_short_below: usize,
    #[pyo3(item)]
    too_long_above: usize,
    #[pyo3(item)]
    ideal_min: usize,
    #[pyo3(item)]
    ideal_max: usize,
    #[pyo3(item)]
    low_density_threshold: f64,
    #[pyo3(item)]
    boilerplate_terms: Vec<String>,
    #[pyo3(item)]
    boilerplate_min_matches: usize,
    #[pyo3(item)]
    boilerplate_penalty: f64,
    #[pyo3(item)]
    duplicate_penalty: f64,
    #[pyo3(item)]
    low_density_penalty: f64,
    #[pyo3(item)]
    length_penalty: f64,
}

impl From<ScoreParams> for score::ScoreConfig {
    fn from(params: ScoreParams) -> Self {
        let mut config = Self {
            length_weight: params.length_weight,
            density_weight: params.density_weight,
            duplicate_weight: params.duplicate_weight,
            structure_weight: params.structure_weight,
            duplicate_score: params.duplicate_score,
            too_short_below: params.too_short_below,
            too_long_above: params.too_long_above,
            ideal_min: params.ideal_min,
            ideal_max: params.ideal_max,
            low_density_threshold: params.low_density_threshold,
            boilerplate_min_matches: params.boilerplate_min_matches,
            boilerplate_penalty: params.boilerplate_penalty,
            duplicate_penalty: params.duplicate_penalty,
            low_density_penalty: params.low_density_penalty,
            length_penalty: params.length_penalty,
            ..Self::default()
        };
        config.set_boilerplate_terms(&params.boilerplate_terms);
        config
    }
}

type ScoreRow = (usize, f64, Vec<&'static str>, usize);

/// `(tokens, score, warnings, python_words)` per chunk, where `python_words` is the
/// `str.split()` word count. `duplicates` carries normalized-text counts across calls;
/// without it, duplicates are counted within `chunks` only.
#[pyfunction]
#[pyo3(signature = (chunks, config=None, duplicates=None))]
fn score_chunks(
    py: Python<'_>,
    chunks: &Bound<'_, PyList>,
    config: Option<ScoreParams>,
    duplicates: Option<PyRefMut<'_, DuplicateCounts>>,
) -> PyResult<Vec<ScoreRow>> {
    let total = chunks.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    let config = config.map(score::ScoreConfig::from).unwrap_or_default();
    let mut fresh = score::DuplicateCounts::new();
    let mut duplicates = duplicates;
    let counts = match duplicates.as_mut() {
        Some(shared) => &mut shared.counts,
        None => &mut fresh,
    };
    let scorer = py.detach(|| score::Scorer::new(config));
    let mut batch: Vec<PyBackedStr> = Vec::with_capacity(total.min(FFI_BATCH_SIZE));
    let mut scored: Vec<score::ScoredChunk> = Vec::with_capacity(total);

    if total <= FFI_BATCH_SIZE {
        for item in chunks.iter() {
            batch.push(item.extract::<PyBackedStr>()?);
        }
        let mut keys = Vec::new();
        py.detach(|| {
            scorer.count_batch(&batch, counts, &mut keys);
            scorer.score_batch(&batch, &keys, counts, &mut scored);
        });
        batch.clear();
    } else {
        let mut keys: Vec<u128> = if counts.is_only_empty() {
            Vec::new()
        } else {
            Vec::with_capacity(total)
        };
        // Pass 1: count all chunks in batches so duplicate_likelihood sees the full list.
        for start in (0..total).step_by(FFI_BATCH_SIZE) {
            let end = (start + FFI_BATCH_SIZE).min(total);
            batch.clear();
            for index in start..end {
                batch.push(chunks.get_item(index)?.extract::<PyBackedStr>()?);
            }
            py.detach(|| scorer.count_batch(&batch, counts, &mut keys));
        }
        // Pass 2: score all chunks in batches against the complete counts.
        for start in (0..total).step_by(FFI_BATCH_SIZE) {
            let end = (start + FFI_BATCH_SIZE).min(total);
            batch.clear();
            for index in start..end {
                batch.push(chunks.get_item(index)?.extract::<PyBackedStr>()?);
            }
            let key_slice = if keys.is_empty() {
                &[]
            } else {
                &keys[start..end]
            };
            py.detach(|| scorer.score_batch(&batch, key_slice, counts, &mut scored));
        }
        batch.clear();
    }

    Ok(scored
        .into_iter()
        .map(|scored| {
            (
                scored.tokens,
                scored.score,
                scored.warnings,
                scored.python_words,
            )
        })
        .collect())
}

/// Normalized-text counts shared by `score_chunks` calls (streamed batches).
#[pyclass(module = "preembed.preembed_core")]
struct DuplicateCounts {
    counts: score::DuplicateCounts,
}

#[pymethods]
impl DuplicateCounts {
    /// `only_empty=True` when the chunks were deduped by normalized text, so only chunks
    /// that normalize to empty text can repeat.
    #[new]
    #[pyo3(signature = (only_empty=false))]
    fn new(only_empty: bool) -> Self {
        Self {
            counts: if only_empty {
                score::DuplicateCounts::only_empty()
            } else {
                score::DuplicateCounts::new()
            },
        }
    }
}

fn invalid_pattern(message: String) -> PyErr {
    PreembedError::InvalidConfig {
        field: "pattern".into(),
        message,
    }
    .into()
}

/// Compiled regex cleaning rules, applied in registration order.
#[pyclass(frozen, module = "preembed.preembed_core")]
struct CleanRuleSet {
    rules: Vec<rules::CleanRule>,
}

#[pymethods]
impl CleanRuleSet {
    #[new]
    fn new(py: Python<'_>, patterns: Vec<(String, String)>) -> PyResult<Self> {
        let rules = py
            .detach(|| {
                patterns
                    .into_iter()
                    .map(|(pattern, replacement)| {
                        Ok(rules::CleanRule {
                            pattern: rules::compile_pattern(&pattern)?,
                            replacement,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()
            })
            .map_err(invalid_pattern)?;
        Ok(Self { rules })
    }

    /// Returns `text` itself when no rule changes it.
    fn apply<'py>(&self, text: Bound<'py, PyString>) -> PyResult<Bound<'py, PyString>> {
        let py = text.py();
        let source = text.to_str()?;
        Ok(
            match py.detach(|| rules::apply_clean_rules(source, &self.rules)) {
                Cow::Borrowed(_) => text.clone(),
                Cow::Owned(changed) => PyString::new(py, &changed),
            },
        )
    }
}

/// Compiled regex set that reports which patterns match each text.
#[pyclass(frozen, module = "preembed.preembed_core")]
struct PatternSet {
    set: regex::RegexSet,
}

#[pymethods]
impl PatternSet {
    #[new]
    fn new(py: Python<'_>, patterns: Vec<String>) -> PyResult<Self> {
        let set = py
            .detach(|| rules::compile_pattern_set(&patterns))
            .map_err(invalid_pattern)?;
        Ok(Self { set })
    }

    fn matches(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<usize>> {
        py.detach(|| {
            texts
                .iter()
                .map(|text| rules::matching_rules(text, &self.set))
                .collect()
        })
    }
}

/// `(retained_id, kind, similarity)` of the retained chunk a chunk duplicates.
type IndexHit = (usize, &'static str, f64);

/// Dedupe state kept across batches: each chunk is checked against everything retained so far.
#[pyclass(module = "preembed.preembed_core")]
struct DedupeIndex {
    index: dedupe::DedupeIndex,
}

#[pymethods]
impl DedupeIndex {
    #[new]
    fn new(
        near_duplicate_threshold: f64,
        exact: bool,
        normalized: bool,
        near_duplicates: bool,
    ) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&near_duplicate_threshold) {
            return Err(PreembedError::InvalidConfig {
                field: "near_duplicate_threshold".into(),
                message: format!("must be between 0 and 1, got {near_duplicate_threshold}"),
            }
            .into());
        }
        Ok(Self {
            index: dedupe::DedupeIndex::new(dedupe::DedupeConfig {
                near_duplicate_threshold,
                exact,
                normalized,
                near_duplicates,
            }),
        })
    }

    /// Per chunk: `None` if retained (it gets the next retained id), else
    /// `(retained_id, kind, similarity)` of the earlier retained chunk it duplicates.
    /// Raises `OverflowError` once the index would exceed its 31-bit tagged ids; chunks of
    /// `chunks` before the failing one stay added.
    fn add(
        &mut self,
        py: Python<'_>,
        chunks: &Bound<'_, PyList>,
    ) -> PyResult<Vec<Option<IndexHit>>> {
        let total = chunks.len();
        let mut results = Vec::with_capacity(total);
        let mut batch: Vec<PyBackedStr> = Vec::with_capacity(total.min(FFI_BATCH_SIZE));
        for start in (0..total).step_by(FFI_BATCH_SIZE) {
            let end = (start + FFI_BATCH_SIZE).min(total);
            batch.clear();
            for index in start..end {
                batch.push(chunks.get_item(index)?.extract::<PyBackedStr>()?);
            }
            let batch_results = py
                .detach(|| {
                    batch
                        .iter()
                        .map(|chunk| {
                            let found = self.index.check_and_add(chunk)?;
                            Ok(
                                found
                                    .map(|found| (found.retained_id, found.kind, found.similarity)),
                            )
                        })
                        .collect::<Result<Vec<_>, dedupe::IndexFull>>()
                })
                .map_err(|error| PyOverflowError::new_err(error.to_string()))?;
            results.extend(batch_results);
        }
        batch.clear();
        Ok(results)
    }
}

#[pymodule]
fn preembed_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(normalize_whitespace, module)?)?;
    module.add_function(wrap_pyfunction!(clean_text, module)?)?;
    module.add_function(wrap_pyfunction!(clean_text_structured, module)?)?;
    module.add_function(wrap_pyfunction!(normalize_structure, module)?)?;
    module.add_function(wrap_pyfunction!(chunk_text_spans, module)?)?;
    module.add_function(wrap_pyfunction!(code_blocks, module)?)?;
    module.add_function(wrap_pyfunction!(dedupe_chunks, module)?)?;
    module.add_function(wrap_pyfunction!(score_chunks, module)?)?;
    module.add_class::<CleanRuleSet>()?;
    module.add_class::<PatternSet>()?;
    module.add_class::<DedupeIndex>()?;
    module.add_class::<DuplicateCounts>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::clean::{clean_text, normalize_whitespace};
    use crate::{chunk, dedupe, score};

    #[test]
    fn normalizes_whitespace() {
        assert_eq!(normalize_whitespace("a\n\n  b\tc"), "a b c");
    }

    #[test]
    fn strips_basic_html() {
        assert_eq!(clean_text("<h1>Hello</h1><p>world</p>"), "Hello world");
    }

    #[test]
    fn strips_script_and_style_blocks_with_attributes() {
        assert_eq!(
            clean_text("<STYLE type=\"text/css\">.x{}</STYLE><p>Hello</p><script>x()</script>"),
            "Hello"
        );
    }

    #[test]
    fn chunks_with_overlap() {
        assert_eq!(
            chunk::chunk_text("one two three four five", 3, 1, true),
            vec!["one two three".to_string(), "three four five".to_string()]
        );
    }

    #[test]
    fn dedupes_normalized_chunks() {
        let chunks = vec!["Hello   world".to_string(), "hello world".to_string()];
        let result =
            dedupe::dedupe_chunks_with_config(&chunks, dedupe::DedupeConfig::default()).unwrap();

        assert_eq!(result.retained_indices, vec![0]);
        assert_eq!(result.duplicates.len(), 1);
        assert_eq!(result.duplicates[0].kind, "normalized");
    }

    #[test]
    fn dedupe_config_can_disable_normalized_chunks() {
        let chunks = vec!["Hello   world".to_string(), "hello world".to_string()];
        let result = dedupe::dedupe_chunks_with_config(
            &chunks,
            dedupe::DedupeConfig {
                exact: true,
                normalized: false,
                near_duplicates: false,
                ..dedupe::DedupeConfig::default()
            },
        )
        .unwrap();

        assert_eq!(result.retained_indices, vec![0, 1]);
        assert!(result.duplicates.is_empty());
    }

    #[test]
    fn dedupe_config_controls_near_duplicate_threshold() {
        let chunks = vec![
            "alpha beta gamma delta epsilon zeta eta".to_string(),
            "alpha beta gamma delta epsilon zeta theta".to_string(),
        ];
        let permissive = dedupe::dedupe_chunks_with_config(
            &chunks,
            dedupe::DedupeConfig {
                near_duplicate_threshold: 0.6,
                exact: false,
                normalized: false,
                near_duplicates: true,
            },
        )
        .unwrap();
        let strict = dedupe::dedupe_chunks_with_config(
            &chunks,
            dedupe::DedupeConfig {
                near_duplicate_threshold: 0.9,
                exact: false,
                normalized: false,
                near_duplicates: true,
            },
        )
        .unwrap();

        assert_eq!(permissive.retained_indices, vec![0]);
        assert_eq!(permissive.duplicates[0].kind, "near_duplicate");
        assert_eq!(strict.retained_indices, vec![0, 1]);
    }

    #[test]
    fn scores_boilerplate() {
        let chunks = vec![
            "Home Login About Contact Privacy Policy".to_string(),
            "Home Login About Contact Privacy Policy".to_string(),
        ];
        let scored = score::score_chunks(&chunks);

        assert!(scored[0].warnings.contains(&"boilerplate"));
        assert!(scored[0].warnings.contains(&"duplicate_likelihood"));
    }
}

#[cfg(test)]
mod proptest_fuzz {
    use crate::{chunk, clean, dedupe, score};
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn clean_text_never_panics(s in "\\PC{0,5000}") {
            let _ = clean::clean_text(&s);
        }

        #[test]
        fn clean_text_strips_script(body in "\\PC{0,500}") {
            let input = format!("<script>{body}</script><p>keep</p>");
            let result = clean::clean_text(&input);
            assert!(!result.to_lowercase().contains("<script>"));
        }

        #[test]
        fn chunk_text_respects_size(
            s in "(([a-z]{1,10} ){1,30}\n\n){1,20}",
            chunk_size in 2usize..200,
            overlap in 0usize..50,
        ) {
            prop_assume!(overlap < chunk_size);
            let chunks = chunk::chunk_text(&s, chunk_size, overlap, true);
            for c in &chunks {
                let words: Vec<&str> = c.split_whitespace().collect();
                prop_assert!(words.len() <= chunk_size, "chunk has {} words, max {}", words.len(), chunk_size);
            }
        }

        #[test]
        fn code_point_spans_count_chars_before_each_offset(
            s in "([a-zé€😀]{1,6}[ \n]){0,80}",
            chunk_size in 1usize..20,
        ) {
            let spans = chunk::chunk_spans(&s, chunk_size, 0, true);
            let expected: Vec<(usize, usize)> = spans
                .iter()
                .map(|&(start, end)| (s[..start].chars().count(), s[..end].chars().count()))
                .collect();
            prop_assert_eq!(crate::code_point_spans(&s, spans), expected);
        }

        #[test]
        fn chunks_are_source_slices(
            s in "(([a-z]{1,8}[ \t]{1,3}){1,20}\n{1,3}){1,15}",
            chunk_size in 1usize..40,
            overlap in 0usize..39,
        ) {
            prop_assume!(overlap < chunk_size);
            for c in chunk::chunk_text(&s, chunk_size, overlap, true) {
                prop_assert!(s.contains(&c), "chunk {:?} is not a slice of the source", c);
            }
        }

        #[test]
        fn semantic_chunks_fit_and_cover_the_source(
            s in "\\PC{0,2000}",
            chunk_size in 1usize..60,
            overlap in 0usize..59,
        ) {
            prop_assume!(overlap < chunk_size);
            let spans = chunk::semantic_chunk_spans(&s, chunk_size, overlap, true);
            let mut covered = 0;
            for &(start, end) in &spans {
                let c = &s[start..end];
                prop_assert!(c.split_whitespace().count() <= chunk_size, "{:?}", c);
                prop_assert!(start <= covered || s[covered..start].trim().is_empty());
                covered = covered.max(end);
            }
            prop_assert!(s[covered..].trim().is_empty());
        }

        #[test]
        fn chunk_text_never_panics(
            s in "\\PC{0,3000}",
            chunk_size in 1usize..500,
            overlap in 0usize..499,
        ) {
            prop_assume!(overlap < chunk_size);
            let _ = chunk::chunk_text(&s, chunk_size, overlap, true);
        }

        #[test]
        fn dedupe_never_adds(chunks in proptest::collection::vec("\\PC{1,200}", 0..30)) {
            let result = dedupe::dedupe_chunks_with_config(&chunks, dedupe::DedupeConfig::default()).unwrap();
            prop_assert!(result.retained_indices.len() <= chunks.len());
        }

        #[test]
        fn dedupe_retained_subset(chunks in proptest::collection::vec("\\PC{1,200}", 1..30)) {
            let result = dedupe::dedupe_chunks_with_config(&chunks, dedupe::DedupeConfig::default()).unwrap();
            prop_assert!(result.retained_indices.iter().all(|&i| i < chunks.len()));
        }

        #[test]
        fn score_in_range(chunks in proptest::collection::vec("\\PC{1,300}", 1..20)) {
            let scored = score::score_chunks(&chunks);
            prop_assert_eq!(scored.len(), chunks.len());
            for s in &scored {
                prop_assert!(s.score >= 0.0 && s.score <= 1.0, "score {} out of range", s.score);
            }
        }

        #[test]
        fn normalize_never_panics(s in "\\PC{0,1000}") {
            let _ = dedupe::normalize_for_dedupe(&s);
        }
    }
}
