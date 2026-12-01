use crate::clean::{fence_open, is_fence_close};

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
    // (index into current_words where a unit starts, whether it is a code line)
    let mut current_units: Vec<(usize, bool)> = Vec::new();
    let mut pending: Vec<(Span, bool)> = split_structural_units(text, preserve_headings)
        .into_iter()
        .map(|unit| (unit, false))
        .rev()
        .collect();

    while let Some((unit, is_code_line)) = pending.pop() {
        let mut unit_words = word_spans(text, unit);
        if unit_words.is_empty() {
            continue;
        }
        if is_code_line {
            // Code lines start at the line start so chunks keep their indentation.
            unit_words[0].0 = unit.0;
        }

        if unit_words.len() > chunk_size {
            // Oversized code is packed line by line instead of being cut mid-line.
            if let Some(lines) = code_lines(text, unit) {
                pending.extend(lines.into_iter().rev().map(|line| (line, true)));
                continue;
            }
            flush_words(&mut chunks, &current_words);
            current_words.clear();
            current_units.clear();
            chunks.extend(split_words(text, &unit_words, chunk_size, overlap));
            continue;
        }

        if !current_words.is_empty() && current_words.len() + unit_words.len() > chunk_size {
            flush_words(&mut chunks, &current_words);
            // Shrink the overlap tail so overlap + next unit still fits in chunk_size.
            let keep = overlap
                .min(chunk_size - unit_words.len())
                .min(current_words.len());
            let cut = whole_line_cut(
                &current_units,
                current_words.len() - keep,
                current_words.len(),
            );
            let starts_a_unit = current_units.iter().any(|(start, _)| *start == cut);
            current_words.drain(..cut);
            current_units.retain(|(start, _)| *start >= cut);
            current_units
                .iter_mut()
                .for_each(|(start, _)| *start -= cut);
            if !starts_a_unit && !current_words.is_empty() {
                // The tail starts inside a prose unit; track that remainder as a unit.
                current_units.insert(0, (0, false));
            }
        }

        current_units.push((current_words.len(), is_code_line));
        current_words.extend(unit_words);
    }

    flush_words(&mut chunks, &current_words);
    chunks
}

/// Move an overlap cut that falls inside a code line forward to the next unit start, so
/// overlap never begins mid-line.
fn whole_line_cut(units: &[(usize, bool)], cut: usize, len: usize) -> usize {
    let Some(position) = units.iter().rposition(|(start, _)| *start <= cut) else {
        return cut;
    };
    let (start, is_code_line) = units[position];
    if !is_code_line || start == cut {
        return cut;
    }
    units.get(position + 1).map_or(len, |(next, _)| *next)
}

fn split_structural_units(text: &str, preserve_headings: bool) -> Vec<Span> {
    let mut units = Vec::new();
    let mut current: Option<Span> = None;
    let mut fence: Option<(char, usize)> = None;
    let mut line_start = 0;

    for raw_line in text.split_inclusive('\n') {
        let line_end = line_start + raw_line.trim_end_matches(['\n', '\r']).len();
        let line = (line_start, line_end);
        let stripped = text[line_start..line_end].trim();
        line_start += raw_line.len();

        if let Some((marker, length)) = fence {
            extend(&mut current, line);
            if is_fence_close(stripped, marker, length) {
                fence = None;
                units.extend(current.take());
            }
            continue;
        }

        if let Some(opened) = fence_open(stripped) {
            extend(&mut current, line);
            fence = Some(opened);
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

/// Non-blank lines of a unit containing a code fence, with each opening fence joined to
/// the line after it and each closing fence to the line before it, so no piece is a bare
/// fence. `None` when the unit has no fence or only one line.
fn code_lines(text: &str, (start, end): Span) -> Option<Vec<Span>> {
    #[derive(PartialEq)]
    enum Kind {
        Open,
        Close,
        Line,
    }

    let mut lines: Vec<(Span, Kind)> = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    let mut position = start;
    for raw_line in text[start..end].split_inclusive('\n') {
        let line_end = position + raw_line.trim_end_matches(['\n', '\r']).len();
        let stripped = text[position..line_end].trim();
        if !stripped.is_empty() {
            let kind = match fence {
                Some((marker, length)) if is_fence_close(stripped, marker, length) => {
                    fence = None;
                    Kind::Close
                }
                Some(_) => Kind::Line,
                None => match fence_open(stripped) {
                    Some(opened) => {
                        fence = Some(opened);
                        Kind::Open
                    }
                    None => Kind::Line,
                },
            };
            lines.push(((position, line_end), kind));
        }
        position += raw_line.len();
    }
    if lines.len() < 2 || lines.iter().all(|(_, kind)| *kind == Kind::Line) {
        return None;
    }

    let mut merged: Vec<Span> = Vec::new();
    let mut carry: Option<usize> = None;
    for ((line_start, line_end), kind) in lines {
        match kind {
            Kind::Open => carry = Some(carry.unwrap_or(line_start)),
            Kind::Close if carry.is_none() && !merged.is_empty() => {
                if let Some(last) = merged.last_mut() {
                    last.1 = line_end;
                }
            }
            _ => merged.push((carry.take().unwrap_or(line_start), line_end)),
        }
    }
    // A trailing unclosed opening fence has no code after it; keep it with the last line.
    if carry.is_some() {
        merged.last_mut()?.1 = end;
    }
    // Nested fences (a ```` block showing a ``` example) can leave pieces that hold only
    // delimiters; join them to the following piece if first, otherwise the previous one.
    let mut index = 0;
    while index < merged.len() && merged.len() > 1 {
        if !only_fences(&text[merged[index].0..merged[index].1]) {
            index += 1;
        } else if index == 0 {
            merged[1].0 = merged[0].0;
            merged.remove(0);
        } else {
            merged[index - 1].1 = merged[index].1;
            merged.remove(index);
        }
    }
    (merged.len() > 1).then_some(merged)
}

/// Whether every non-blank line is a code fence delimiter.
fn only_fences(piece: &str) -> bool {
    piece
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .all(|line| {
            fence_open(line).is_some()
                || (line.len() >= 3 && line.chars().all(|c| c == '`' || c == '~'))
        })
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

fn split_words(text: &str, words: &[Span], chunk_size: usize, overlap: usize) -> Vec<Span> {
    let overlap = overlap.min(chunk_size.saturating_sub(1));
    let mut chunks = Vec::new();
    let mut start = 0;

    while start < words.len() {
        let mut end = (start + chunk_size).min(words.len());
        // Trailing code fences must not form a chunk on their own: cut before the last
        // code word so they keep it company.
        let is_fence = |&(a, b): &Span| fence_open(&text[a..b]).is_some();
        if end < words.len() && words[end..].iter().all(is_fence) {
            if let Some(last_code) = words[start + 1..end].iter().rposition(|w| !is_fence(w)) {
                end = start + 1 + last_code;
            }
        }
        flush_words(&mut chunks, &words[start..end]);
        if end == words.len() {
            break;
        }
        start = end.saturating_sub(overlap).max(start + 1);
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
    fn oversized_code_block_splits_on_lines_and_keeps_fences_with_code() {
        let code: Vec<String> = (0..12).map(|i| format!("x{i} = {i}  # value")).collect();
        let source = format!(
            "Intro text.\n\n```python\n{}\n```\n\nAfter.",
            code.join("\n")
        );

        for chunk_size in 2..20 {
            for overlap in [0, 1] {
                let chunks = chunk_text(&source, chunk_size, overlap, true);
                for chunk in &chunks {
                    assert!(chunk.split_whitespace().count() <= chunk_size);
                    assert!(
                        !chunk.split_whitespace().all(|w| w.starts_with("```")),
                        "bare fence at chunk_size {chunk_size}: {chunks:?}"
                    );
                    // Each code line is 5 words; with its fence it needs 6.
                    if chunk_size >= 6 {
                        for line in chunk.lines().filter(|l| l.starts_with('x')) {
                            assert!(line.ends_with("value"), "mid-line split: {chunk:?}");
                        }
                    }
                }
            }
        }
        let chunks = chunk_text(&source, 12, 0, true);
        assert!(chunks
            .iter()
            .any(|c| c.contains("```python\nx0 = 0  # value")));
        assert!(chunks.iter().any(|c| c.contains("x11 = 11  # value\n```")));
    }

    #[test]
    fn code_chunks_keep_indentation_and_overlap_whole_lines() {
        let code: Vec<String> = (0..10)
            .map(|i| format!("    x{i} = {i}  # value"))
            .collect();
        let source = format!("```python\ndef f():\n{}\n```", code.join("\n"));

        for overlap in [0, 2, 5, 7] {
            let chunks = chunk_text(&source, 12, overlap, true);
            for chunk in &chunks[1..] {
                let first = chunk.lines().next().unwrap();
                assert!(
                    first.starts_with("    x") && first.ends_with("value"),
                    "overlap {overlap}: chunk starts mid-line or unindented: {chunk:?}"
                );
            }
        }
    }

    #[test]
    fn longer_fence_is_not_closed_by_shorter_inner_fence() {
        let inner: Vec<String> = (0..8).map(|i| format!("line {i} of the example")).collect();
        let source = format!(
            "````\n```python\n{}\n```\n````\n\nAfter text.",
            inner.join("\n")
        );

        let chunks = chunk_text(&source, 12, 0, true);

        assert!(chunks
            .iter()
            .all(|c| !c.split_whitespace().all(|w| w.starts_with('`'))));
        assert!(
            chunks.last().unwrap().ends_with("````\n\nAfter text.")
                || chunks.last().unwrap() == "After text."
        );
    }

    #[test]
    fn trailing_unclosed_fence_is_kept_when_splitting() {
        let chunks = chunk_text("a b c\nd e f\n```", 4, 0, true);

        assert!(chunks.iter().any(|c| c.contains("```")), "{chunks:?}");
    }

    #[test]
    fn nested_fence_example_never_yields_delimiter_only_chunks() {
        let code: Vec<String> = (0..6)
            .map(|i| format!("step_{i} = run(task_{i}, retries=3, timeout=30, log=True)"))
            .collect();
        let source = format!("````markdown\n```python\n{}\n```\n````", code.join("\n"));

        for chunk_size in 3..20 {
            for chunk in chunk_text(&source, chunk_size, 0, true) {
                assert!(
                    !chunk.split_whitespace().all(|w| w.starts_with('`')),
                    "chunk_size {chunk_size}: {chunk:?}"
                );
            }
        }
    }

    #[test]
    fn overlap_larger_than_shortened_chunk_keeps_all_content() {
        let source = "````markdown\n```python\npass\n```\n````";

        let chunks = chunk_text(source, 4, 3, true);

        let joined = chunks.join(" ");
        for word in source.split_whitespace() {
            assert!(joined.contains(word), "{word} missing from {chunks:?}");
        }
    }

    #[test]
    fn handles_crlf_and_multibyte_text() {
        let chunks = chunk_text("héllo wörld\r\n\r\nñandú 🚀", 2, 0, true);

        assert_eq!(chunks, vec!["héllo wörld", "ñandú 🚀"]);
    }
}
