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
    let mut pending: Vec<(Span, bool)> = structural_units(text, preserve_headings)
        .into_iter()
        .map(|unit| (unit, false))
        .rev()
        .collect();

    let mut unit_words: Vec<Span> = Vec::new();
    while let Some((unit, is_code_line)) = pending.pop() {
        unit_words.clear();
        word_spans_into(text, unit, &mut unit_words);
        if unit_words.is_empty() {
            continue;
        }
        if is_code_line {
            // Code lines start at the line start so chunks keep their indentation.
            unit_words[0].0 = unit.0;
        }

        if unit_words.len() > chunk_size {
            // Oversized code is packed line by line instead of being cut mid-line.
            if let Some(lines) = code_lines(text, unit, preserve_headings) {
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
            let mut cut = whole_line_cut(
                &current_units,
                current_words.len() - keep,
                current_words.len(),
            );
            if preserve_headings {
                cut = past_partial_heading(text, &current_words, &current_units, cut);
            }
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
        current_words.extend_from_slice(&unit_words);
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

/// Move an overlap cut that falls inside a heading line forward past that line, so overlap
/// never begins with the tail of a heading.
fn past_partial_heading(
    text: &str,
    words: &[Span],
    units: &[(usize, bool)],
    mut cut: usize,
) -> usize {
    let Some(&(unit_start, _)) = units.iter().rev().find(|(start, _)| *start <= cut) else {
        return cut;
    };
    if unit_start == cut || cut >= words.len() {
        return cut;
    }
    let Some(heading_end) = heading_prefix_end(text, (words[unit_start].0, text.len())) else {
        return cut;
    };
    while cut < words.len() && words[cut].0 < heading_end {
        cut += 1;
    }
    cut
}

/// Structural units, with each heading-only unit joined to the unit after it when
/// `preserve_headings` is set, so a heading always travels with its body.
fn structural_units(text: &str, preserve_headings: bool) -> Vec<Span> {
    let units = split_structural_units(text, preserve_headings);
    if !preserve_headings {
        return units;
    }
    let mut joined = Vec::with_capacity(units.len());
    let mut headings: Option<Span> = None;
    for unit in units {
        let slice = &text[unit.0..unit.1];
        if slice.trim_start().starts_with('#') && !slice.contains('\n') {
            extend(&mut headings, unit);
        } else {
            joined.push((headings.take().map_or(unit.0, |(start, _)| start), unit.1));
        }
    }
    joined.extend(headings);
    joined
}

/// End of the heading lines (and blank lines between them) that open `span`, if any.
fn heading_prefix_end(text: &str, (start, end): Span) -> Option<usize> {
    let mut heading_end = None;
    let mut position = start;
    for raw_line in text[start..end].split_inclusive('\n') {
        let stripped = raw_line.trim();
        if stripped.starts_with('#') {
            heading_end = Some(position + raw_line.trim_end_matches(['\n', '\r']).len());
        } else if !stripped.is_empty() {
            break;
        }
        position += raw_line.len();
    }
    heading_end
}

/// Join the leading pieces of a split unit that hold only its opening heading lines to the
/// first piece after them.
fn glue_heading(text: &str, unit: Span, pieces: &mut Vec<Span>) {
    let Some(heading_end) = heading_prefix_end(text, unit) else {
        return;
    };
    let heading_pieces = pieces
        .iter()
        .take_while(|(_, end)| *end <= heading_end)
        .count();
    if heading_pieces > 0 && heading_pieces < pieces.len() {
        pieces[heading_pieces].0 = pieces[0].0;
        pieces.drain(..heading_pieces);
    }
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
/// fence. With `headings`, opening heading lines join the first code piece too. `None` when
/// the unit has no fence or only one line.
fn code_lines(text: &str, (start, end): Span, headings: bool) -> Option<Vec<Span>> {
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
    if headings {
        glue_heading(text, (start, end), &mut merged);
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

fn word_spans(text: &str, unit: Span) -> Vec<Span> {
    let mut words = Vec::new();
    word_spans_into(text, unit, &mut words);
    words
}

/// Appends the word spans of `unit` to `words`. Word mode calls this per unit with one
/// reused buffer. Kept inline: it stopped being inlined once semantic mode added more
/// callers (about 12% slower word chunking).
#[inline(always)]
fn word_spans_into(text: &str, (start, end): Span, words: &mut Vec<Span>) {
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
}

fn split_words(text: &str, words: &[Span], chunk_size: usize, overlap: usize) -> Vec<Span> {
    let overlap = overlap.min(chunk_size.saturating_sub(1));
    let mut chunks = Vec::new();
    let mut start = 0;
    // Words from `fence_tail` on are all code fences; the word before it is the last code
    // word. Computed once, so runs of fences stay linear.
    let fence_tail = words.len()
        - words
            .iter()
            .rev()
            .take_while(|&&(a, b)| fence_open(&text[a..b]).is_some())
            .count();

    while start < words.len() {
        let mut end = (start + chunk_size).min(words.len());
        // Trailing code fences must not form a chunk on their own: cut before the last
        // code word so they keep it company.
        if end < words.len() && end >= fence_tail && fence_tail > start + 1 {
            end = fence_tail - 1;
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

/// Granularity of a semantic unit; oversized units are split one level finer.
#[derive(Clone, Copy, PartialEq)]
enum Level {
    Paragraph,
    Sentence,
    Word,
}

/// Lowercase words that end in a period without ending a sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "cf", "al", "fig", "approx",
];

/// Split text into chunks of at most `chunk_size` words along natural boundaries.
///
/// Paragraphs (and fenced code blocks) are kept whole when they fit; larger ones split
/// into sentences (code blocks into lines), and sentences that are still too large into
/// words. Adjacent units are packed greedily, and overlap repeats whole trailing units
/// of at most `overlap` words, so every chunk starts and ends on a unit boundary. Each
/// chunk is an exact slice of `text`; this returns their byte ranges, in order.
pub fn semantic_chunk_spans(
    text: &str,
    chunk_size: usize,
    overlap: usize,
    preserve_headings: bool,
) -> Vec<Span> {
    let mut chunks = Vec::new();
    // (unit, word count) packed into the chunk being built.
    let mut current: Vec<(Span, usize)> = Vec::new();
    let mut current_words = 0;
    let mut pending: Vec<(Span, Level)> = structural_units(text, preserve_headings)
        .into_iter()
        .filter_map(|unit| trim_span(text, unit))
        .map(|unit| (unit, Level::Paragraph))
        .rev()
        .collect();

    while let Some((unit, level)) = pending.pop() {
        let words = text[unit.0..unit.1].split_whitespace().count();
        if words == 0 {
            continue;
        }
        if words > chunk_size && level != Level::Word {
            pending.extend(
                split_unit(text, unit, level, chunk_size, preserve_headings)
                    .into_iter()
                    .rev(),
            );
            continue;
        }

        if !current.is_empty() && current_words + words > chunk_size {
            chunks.push((current[0].0 .0, current[current.len() - 1].0 .1));
            // Keep the longest run of trailing units that fits the overlap and still
            // leaves room for this unit; it is always shorter than the flushed chunk.
            let budget = overlap.min(chunk_size.saturating_sub(words));
            let mut kept = 0;
            let mut cut = current.len();
            while cut > 0 && kept + current[cut - 1].1 <= budget {
                cut -= 1;
                kept += current[cut].1;
            }
            current.drain(..cut);
            current_words = kept;
        }

        current.push((unit, words));
        current_words += words;
    }

    if let (Some(first), Some(last)) = (current.first(), current.last()) {
        chunks.push((first.0 .0, last.0 .1));
    }
    chunks
}

/// Pieces of an oversized unit, one level finer than `level`. With `headings`, the heading
/// lines that open the unit stay with the first piece after them.
fn split_unit(
    text: &str,
    unit: Span,
    level: Level,
    chunk_size: usize,
    headings: bool,
) -> Vec<(Span, Level)> {
    if level == Level::Paragraph {
        if let Some(lines) = code_lines(text, unit, headings) {
            return lines
                .into_iter()
                .map(|line| (line, Level::Sentence))
                .collect();
        }
        let mut sentences = sentence_spans(text, unit);
        if headings {
            glue_heading(text, unit, &mut sentences);
        }
        if sentences.len() > 1 {
            return sentences
                .into_iter()
                .map(|sentence| (sentence, Level::Sentence))
                .collect();
        }
    }
    let heading = headings
        .then(|| heading_prefix_end(text, unit))
        .flatten()
        .filter(|&end| {
            !text[end..unit.1].trim().is_empty()
                && text[unit.0..end].split_whitespace().count() < chunk_size
        });
    let body = (heading.unwrap_or(unit.0), unit.1);
    let mut words = word_spans(text, body);
    // Like word mode, avoid leaving a code fence on its own: the leading fences nearest the
    // code join the first code word and trailing fences the last one, as long as the
    // combined piece still fits in `chunk_size` words.
    let is_fence = |&(a, b): &Span| fence_open(&text[a..b]).is_some();
    let lead = words.iter().take_while(|w| is_fence(w)).count();
    let trail = words[lead..]
        .iter()
        .rev()
        .take_while(|w| is_fence(w))
        .count();
    if lead + trail < words.len() {
        let first_code = lead;
        let last_code = words.len() - trail - 1;
        let attach_lead = lead.min(chunk_size.saturating_sub(1));
        let first_piece = if first_code == last_code {
            1 + attach_lead
        } else {
            1
        };
        let attach_trail = trail.min(chunk_size.saturating_sub(first_piece));
        words[first_code].0 = words[first_code - attach_lead].0;
        words[last_code].1 = words[last_code + attach_trail].1;
        words.drain(last_code + 1..=last_code + attach_trail);
        words.drain(first_code - attach_lead..first_code);
    }
    if let Some(heading_end) = heading {
        // The heading joins the first body piece when both fit in one chunk, and otherwise
        // stays one piece.
        let combined = (unit.0, words[0].1);
        if text[combined.0..combined.1].split_whitespace().count() <= chunk_size {
            words[0] = combined;
        } else {
            words.insert(0, (unit.0, heading_end));
        }
    }
    words.into_iter().map(|word| (word, Level::Word)).collect()
}

/// `span` without leading and trailing whitespace; `None` if nothing is left.
fn trim_span(text: &str, (start, end): Span) -> Option<Span> {
    let slice = &text[start..end];
    let trimmed_start = slice.trim_start();
    if trimmed_start.is_empty() {
        return None;
    }
    let new_start = start + (slice.len() - trimmed_start.len());
    Some((new_start, new_start + trimmed_start.trim_end().len()))
}

/// Sentences of a unit: a sentence ends after `.`, `!` or `?` (plus any closing quotes or
/// brackets) followed by whitespace, unless the period ends a known abbreviation, an
/// initial, or a dotted form like "e.g." or "U.S.".
fn sentence_spans(text: &str, (start, end): Span) -> Vec<Span> {
    let slice = &text[start..end];
    let mut sentences = Vec::new();
    let mut sentence_start: Option<usize> = None;
    let mut chars = slice.char_indices().peekable();

    while let Some((offset, character)) = chars.next() {
        if character.is_whitespace() {
            continue;
        }
        let begin = *sentence_start.get_or_insert(offset);
        if !matches!(character, '.' | '!' | '?') {
            continue;
        }
        let mut punct_end = offset + character.len_utf8();
        let mut repeated_terminal = false;
        while let Some(&(next_offset, next)) = chars.peek() {
            match next {
                '.' | '!' | '?' => repeated_terminal = true,
                '"' | '\'' | ')' | ']' | '”' | '’' | '»' => {}
                _ => break,
            }
            punct_end = next_offset + next.len_utf8();
            chars.next();
        }
        let at_whitespace = chars.peek().is_some_and(|&(_, next)| next.is_whitespace());
        // Only checked at a candidate boundary, so each word is scanned at most once.
        if at_whitespace
            && !(character == '.' && !repeated_terminal && is_abbreviation(&slice[begin..offset]))
        {
            sentences.push((start + begin, start + punct_end));
            sentence_start = None;
        }
    }
    if let Some(begin) = sentence_start {
        sentences.push((start + begin, end));
    }
    sentences
}

/// Whether the word before a period (taken from `before`) marks an abbreviation.
fn is_abbreviation(before: &str) -> bool {
    let word = before
        .rsplit(char::is_whitespace)
        .next()
        .unwrap_or("")
        .trim_start_matches(['(', '[', '"', '\'', '“', '‘']);
    let mut letters = word.chars();
    let single_initial = matches!(
        (letters.next(), letters.next()),
        (Some(first), None) if first.is_uppercase()
    );
    single_initial
        || (word.contains('.')
            && word
                .split('.')
                .all(|part| part.chars().count() == 1 && part.chars().all(char::is_alphabetic)))
        || ABBREVIATIONS
            .iter()
            .any(|abbreviation| word.eq_ignore_ascii_case(abbreviation))
}

#[cfg(test)]
mod tests {
    use super::{chunk_text, semantic_chunk_spans};

    fn semantic_chunks(
        text: &str,
        chunk_size: usize,
        overlap: usize,
        preserve_headings: bool,
    ) -> Vec<&str> {
        semantic_chunk_spans(text, chunk_size, overlap, preserve_headings)
            .into_iter()
            .map(|(start, end)| &text[start..end])
            .collect()
    }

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
    fn semantic_splits_oversized_paragraph_at_sentence_ends() {
        let chunks = semantic_chunks(
            "First sentence here. Second one is here! Third is short?",
            6,
            0,
            true,
        );

        assert_eq!(
            chunks,
            vec![
                "First sentence here.",
                "Second one is here!",
                "Third is short?"
            ]
        );
    }

    #[test]
    fn semantic_packs_whole_paragraphs_before_splitting() {
        let chunks = semantic_chunks("a b\n\nc d\n\ne f g", 4, 0, true);

        assert_eq!(chunks, vec!["a b\n\nc d", "e f g"]);
    }

    #[test]
    fn semantic_does_not_split_abbreviations_or_decimals() {
        let chunks = semantic_chunks(
            "Use tools e.g. hammers now. Dr. Smith agreed fully. Pi is 3.14 exactly.",
            6,
            0,
            true,
        );

        assert_eq!(
            chunks,
            vec![
                "Use tools e.g. hammers now.",
                "Dr. Smith agreed fully.",
                "Pi is 3.14 exactly."
            ]
        );
    }

    #[test]
    fn semantic_oversized_sentence_falls_back_to_words() {
        let chunks = semantic_chunks("Short one. a b c d e f g h.", 3, 0, true);

        assert_eq!(chunks, vec!["Short one. a", "b c d", "e f g", "h."]);
    }

    #[test]
    fn semantic_overlap_repeats_whole_sentences() {
        let chunks = semantic_chunks("One two. Three four. Five six.", 4, 2, true);

        assert_eq!(
            chunks,
            vec!["One two. Three four.", "Three four. Five six."]
        );
    }

    #[test]
    fn semantic_keeps_code_blocks_whole_or_split_on_lines() {
        let source = "Intro text. More.\n\n```python\ndef f(x):\n    return x\n```";
        assert_eq!(
            semantic_chunks(source, 7, 0, true),
            vec![
                "Intro text. More.",
                "```python\ndef f(x):\n    return x\n```"
            ]
        );

        let chunks = semantic_chunks(source, 4, 0, true);
        assert!(chunks.contains(&"    return x\n```"), "{chunks:?}");
    }

    #[test]
    fn semantic_word_fallback_keeps_fences_with_code() {
        let chunks = semantic_chunks("```\nx = a b c\n```", 3, 0, true);

        assert_eq!(chunks, vec!["```\nx =", "a b", "c\n```"]);
    }

    #[test]
    fn semantic_nested_fences_respect_chunk_size() {
        let source = "````markdown\n```python\npass\n```\n````";

        for prefix in ["", "Intro words here.\n\n"] {
            let text = format!("{prefix}{source}");
            let chunks = semantic_chunks(&text, 4, 3, true);

            assert!(
                chunks.iter().all(|c| c.split_whitespace().count() <= 4),
                "{chunks:?}"
            );
            assert_eq!(
                chunks
                    .join(" ")
                    .split_whitespace()
                    .filter(|w| *w == "pass")
                    .count(),
                1
            );
        }
    }

    #[test]
    fn semantic_abbreviation_inside_brackets_does_not_end_sentence() {
        let chunks = semantic_chunks("First. Costs (approx.) five dollars.", 4, 0, true);

        assert_eq!(chunks, vec!["First.", "Costs (approx.) five dollars."]);
    }

    #[test]
    fn semantic_domain_names_are_not_abbreviations() {
        let chunks = semantic_chunks("Visit example.com. Read this guide.", 3, 0, true);

        assert_eq!(chunks, vec!["Visit example.com.", "Read this guide."]);
    }

    #[test]
    fn semantic_long_dotted_token_is_linear() {
        let text = format!("{} end. Next one.", "a.".repeat(200_000));
        let start = std::time::Instant::now();

        let chunks = semantic_chunks(&text, 2, 0, true);

        assert_eq!(chunks.len(), 2);
        // Quadratic scanning takes minutes here; the bound is loose for busy CI runners.
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
    }

    #[test]
    fn semantic_handles_multibyte_text() {
        let chunks = semantic_chunks("Ça va très bien. Énorme ñandú 🚀! Fin.", 4, 0, true);

        assert_eq!(chunks, vec!["Ça va très bien.", "Énorme ñandú 🚀! Fin."]);
    }

    fn words(prefix: &str, count: usize) -> String {
        (0..count)
            .map(|i| format!("{prefix}{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn ends_with_heading(chunk: &str) -> bool {
        chunk
            .lines()
            .last()
            .is_some_and(|line| line.trim_start().starts_with('#'))
    }

    #[test]
    fn heading_starts_the_chunk_with_its_body() {
        let text = format!(
            "# Intro\n\n{}\n\n## Setup Guide\n\n{}",
            words("a", 45),
            words("b", 30)
        );

        let word_chunks = chunk_text(&text, 50, 0, true);
        let semantic = semantic_chunks(&text, 50, 0, true);

        for chunks in [word_chunks.iter().map(String::as_str).collect(), semantic] {
            assert_eq!(chunks.len(), 2, "{chunks:?}");
            assert!(chunks[0].ends_with("a44"), "{chunks:?}");
            assert!(chunks[1].starts_with("## Setup Guide\n\nb0"), "{chunks:?}");
        }
    }

    #[test]
    fn oversized_section_keeps_heading_with_first_body_words() {
        let prose = format!("Intro words.\n\n## Usage\n\n{}", words("b", 60));
        let code = format!(
            "Intro words.\n\n## Example\n\n```python\n{}\n```",
            (0..20)
                .map(|i| format!("x{i} = {i}"))
                .collect::<Vec<_>>()
                .join("\n")
        );

        for text in [prose, code] {
            let word_chunks = chunk_text(&text, 10, 0, true);
            let semantic = semantic_chunks(&text, 10, 0, true);
            for chunks in [word_chunks.iter().map(String::as_str).collect(), semantic] {
                assert!(
                    chunks[..chunks.len() - 1]
                        .iter()
                        .all(|c| !ends_with_heading(c)),
                    "{chunks:?}"
                );
                assert!(chunks.iter().all(|c| text.contains(c)));
            }
        }
    }

    #[test]
    fn heading_with_trailing_spaces_joins_split_code() {
        let text = "Intro words.\n\n## Setup  \n\n```python\nx0 = 0\nx1 = 1\nx2 = 2\n```";

        let chunks = chunk_text(text, 6, 0, true);

        assert!(
            chunks[..chunks.len() - 1]
                .iter()
                .all(|c| !ends_with_heading(c)),
            "{chunks:?}"
        );
    }

    #[test]
    fn semantic_question_heading_is_not_split_from_its_body() {
        let text = format!(
            "{}\n\n## Why?\n\nBecause it works. {}.",
            words("a", 7),
            words("b", 6)
        );

        let chunks = semantic_chunks(&text, 10, 0, true);

        assert!(chunks[0].ends_with("a6"), "{chunks:?}");
        assert!(chunks[1].starts_with("## Why?\n\nBecause"), "{chunks:?}");
    }

    #[test]
    fn overlap_does_not_start_inside_a_heading() {
        let text = format!(
            "{}\n\n## Setup Guide\n\n{}\n\n{}",
            words("a", 40),
            words("b", 5),
            words("c", 10)
        );

        let chunks = chunk_text(&text, 50, 6, true);

        assert_eq!(chunks.len(), 2, "{chunks:?}");
        assert!(chunks[1].starts_with("b0"), "{chunks:?}");
        assert!(chunk_text(&text, 50, 8, true)[1].starts_with("## Setup Guide"));
    }

    #[test]
    fn handles_crlf_and_multibyte_text() {
        let chunks = chunk_text("héllo wörld\r\n\r\nñandú 🚀", 2, 0, true);

        assert_eq!(chunks, vec!["héllo wörld", "ñandú 🚀"]);
    }
}

#[cfg(test)]
mod split_words_equivalence {
    use super::{fence_open, split_words, word_spans, Span};
    use proptest::prelude::*;

    /// `split_words` before the trailing fence run was computed once (quadratic on runs of
    /// fences).
    fn reference(text: &str, words: &[Span], chunk_size: usize, overlap: usize) -> Vec<Span> {
        let overlap = overlap.min(chunk_size.saturating_sub(1));
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < words.len() {
            let mut end = (start + chunk_size).min(words.len());
            let is_fence = |&(a, b): &Span| fence_open(&text[a..b]).is_some();
            if end < words.len() && words[end..].iter().all(is_fence) {
                if let Some(last_code) = words[start + 1..end].iter().rposition(|w| !is_fence(w)) {
                    end = start + 1 + last_code;
                }
            }
            chunks.push((words[start].0, words[end - 1].1));
            if end == words.len() {
                break;
            }
            start = end.saturating_sub(overlap).max(start + 1);
        }
        chunks
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(500))]

        #[test]
        fn matches_reference(
            words in proptest::collection::vec(
                prop::sample::select(vec!["a", "b", "```", "~~~", "````py", "``", "x```"]),
                0..40,
            ),
            chunk_size in 1usize..12,
            overlap in 0usize..12,
        ) {
            let text = words.join(" ");
            let spans = word_spans(&text, (0, text.len()));
            prop_assert_eq!(
                split_words(&text, &spans, chunk_size, overlap),
                reference(&text, &spans, chunk_size, overlap)
            );
        }
    }
}
