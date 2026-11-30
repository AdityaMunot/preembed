/// Byte range `[start, end)` of a word or unit inside the source text.
pub type Span = (usize, usize);

/// Split text into chunks of at most `chunk_size` words.
///
/// Each chunk is an exact slice of `text` from its first to its last word, so line breaks
/// and code indentation inside a chunk are preserved.
pub fn chunk_text(
    text: &str,
    chunk_size: usize,
    overlap: usize,
    preserve_headings: bool,
) -> Vec<String> {
    chunk_spans(text, chunk_size, overlap, preserve_headings)
        .into_iter()
        .map(|(start, end)| text[start..end].to_string())
        .collect()
}

/// Byte ranges of the chunks `chunk_text` would return, in order.
pub fn chunk_spans(
    text: &str,
    chunk_size: usize,
    overlap: usize,
    preserve_headings: bool,
) -> Vec<Span> {
    let mut chunks = Vec::new();
    let mut current_words: Vec<Span> = Vec::new();

    for unit in split_structural_units(text, preserve_headings) {
        let unit_words = word_spans(text, unit);
        if unit_words.is_empty() {
            continue;
        }

        if unit_words.len() > chunk_size {
            flush_words(&mut chunks, &current_words);
            current_words.clear();
            chunks.extend(split_words(&unit_words, chunk_size, overlap));
            continue;
        }

        if !current_words.is_empty() && current_words.len() + unit_words.len() > chunk_size {
            flush_words(&mut chunks, &current_words);
            // Shrink the overlap tail so overlap + next unit still fits in chunk_size.
            let keep = overlap
                .min(chunk_size - unit_words.len())
                .min(current_words.len());
            current_words.drain(..current_words.len() - keep);
        }

        current_words.extend(unit_words);
    }

    flush_words(&mut chunks, &current_words);
    chunks
}

fn split_structural_units(text: &str, preserve_headings: bool) -> Vec<Span> {
    let mut units = Vec::new();
    let mut current: Option<Span> = None;
    let mut in_code_block = false;
    let mut line_start = 0;

    for raw_line in text.split_inclusive('\n') {
        let line_end = line_start + raw_line.trim_end_matches(['\n', '\r']).len();
        let line = (line_start, line_end);
        let stripped = text[line_start..line_end].trim();
        line_start += raw_line.len();

        if stripped.starts_with("```") {
            extend(&mut current, line);
            in_code_block = !in_code_block;
            if !in_code_block {
                units.extend(current.take());
            }
            continue;
        }

        if in_code_block {
            extend(&mut current, line);
            continue;
        }

        if stripped.is_empty() {
            units.extend(current.take());
            continue;
        }

        if preserve_headings && stripped.starts_with('#') {
            units.extend(current.take());
        }

        extend(&mut current, line);
    }

    units.extend(current);
    units
}

fn extend(current: &mut Option<Span>, line: Span) {
    *current = Some(match *current {
        Some((start, _)) => (start, line.1),
        None => line,
    });
}

fn word_spans(text: &str, (start, end): Span) -> Vec<Span> {
    let mut words = Vec::new();
    let mut word_start: Option<usize> = None;

    for (offset, character) in text[start..end].char_indices() {
        let position = start + offset;
        match (character.is_whitespace(), word_start) {
            (true, Some(begin)) => {
                words.push((begin, position));
                word_start = None;
            }
            (false, None) => word_start = Some(position),
            _ => {}
        }
    }
    if let Some(begin) = word_start {
        words.push((begin, end));
    }

    words
}

fn split_words(words: &[Span], chunk_size: usize, overlap: usize) -> Vec<Span> {
    let overlap = overlap.min(chunk_size.saturating_sub(1));
    let mut chunks = Vec::new();
    let mut start = 0;

    while start < words.len() {
        let end = (start + chunk_size).min(words.len());
        flush_words(&mut chunks, &words[start..end]);
        if end == words.len() {
            break;
        }
        start = end - overlap;
    }

    chunks
}

fn flush_words(chunks: &mut Vec<Span>, words: &[Span]) {
    if let (Some(first), Some(last)) = (words.first(), words.last()) {
        chunks.push((first.0, last.1));
    }
}

#[cfg(test)]
mod tests {
    use super::chunk_text;

    #[test]
    fn overlap_is_trimmed_to_respect_chunk_size_across_units() {
        let chunks = chunk_text("one two three four\n\nfive six seven eight", 5, 4, true);

        assert_eq!(
            chunks,
            vec!["one two three four", "four\n\nfive six seven eight"]
        );
        assert!(chunks.iter().all(|c| c.split_whitespace().count() <= 5));
    }

    #[test]
    fn overlap_is_dropped_when_next_unit_fills_chunk() {
        let chunks = chunk_text("alpha beta\n\ngamma delta epsilon", 3, 2, true);

        assert_eq!(chunks, vec!["alpha beta", "gamma delta epsilon"]);
    }

    #[test]
    fn chunks_are_exact_source_slices_that_keep_code_indentation() {
        let source = "Intro text\n\n```python\ndef f(x):\n    return x\n```\n\nOutro";

        let chunks = chunk_text(source, 50, 0, true);

        assert_eq!(chunks, vec![source.to_string()]);
    }

    #[test]
    fn oversized_unit_split_keeps_inner_line_breaks() {
        let chunks = chunk_text("a b\nc d\ne f", 3, 1, true);

        assert_eq!(chunks, vec!["a b\nc", "c d\ne", "e f"]);
    }

    #[test]
    fn handles_crlf_and_multibyte_text() {
        let chunks = chunk_text("héllo wörld\r\n\r\nñandú 🚀", 2, 0, true);

        assert_eq!(chunks, vec!["héllo wörld", "ñandú 🚀"]);
    }
}
