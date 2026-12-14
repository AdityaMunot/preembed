use std::collections::{HashMap, HashSet};

pub fn normalize_whitespace(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut needs_space = false;

    for part in text.split_whitespace() {
        if needs_space {
            output.push(' ');
        }
        output.push_str(part);
        needs_space = true;
    }

    output
}

pub fn clean_text(text: &str) -> String {
    let without_tags = strip_html_noise(text, false);

    normalize_whitespace(&without_tags)
}

/// Clean text while keeping line and paragraph boundaries so structural chunking still works.
pub fn clean_text_structured(text: &str) -> String {
    let without_tags = strip_html_noise(text, true);

    normalize_structure(&without_tags)
}

/// Collapse whitespace within lines and keep at most one blank line between blocks.
///
/// Lines inside fenced code blocks keep their indentation; only trailing whitespace is
/// removed.
pub fn normalize_structure(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut pending_blank = false;
    let mut fence: Option<(char, usize)> = None;

    for line in text.lines() {
        if let Some((marker, length)) = fence {
            let trimmed = line.trim();
            output.push('\n');
            if is_fence_close(trimmed, marker, length) {
                output.push_str(trimmed);
                fence = None;
            } else {
                output.push_str(line.trim_end());
            }
            continue;
        }

        // Whitespace-normalize the line straight into `output` (no per-line String).
        let mut words = line.split_whitespace();
        let Some(first) = words.next() else {
            pending_blank = !output.is_empty();
            continue;
        };
        if !output.is_empty() {
            output.push_str(if pending_blank { "\n\n" } else { "\n" });
        }
        let line_start = output.len();
        output.push_str(first);
        for word in words {
            output.push(' ');
            output.push_str(word);
        }
        pending_blank = false;
        fence = fence_open(&output[line_start..]);
    }

    output.truncate(output.trim_end().len());
    output
}

/// Marker character and length of a code fence opened by this (trimmed) line.
pub(crate) fn fence_open(line: &str) -> Option<(char, usize)> {
    let marker = line.chars().next().filter(|c| *c == '`' || *c == '~')?;
    let length = line.chars().take_while(|c| *c == marker).count();
    // A backtick fence's info string cannot contain backticks (``` `x` ``` is inline code).
    let info_has_backtick = marker == '`' && line[length..].contains('`');
    (length >= 3 && !info_has_backtick).then_some((marker, length))
}

pub(crate) fn is_fence_close(line: &str, marker: char, length: usize) -> bool {
    line.chars().count() >= length && line.chars().all(|c| c == marker)
}

/// Python's `str.isspace`: Unicode White_Space plus the ASCII separators U+001C..U+001F.
pub(crate) fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `(content start, content end, language)` of each fenced code block, in code points.
///
/// Lines are split on `\n` and trimmed like Python's `str.strip()`; an unclosed block
/// runs to the end of the text.
pub fn code_blocks(text: &str) -> Vec<(usize, usize, String)> {
    let ascii = text.is_ascii();
    let mut blocks = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    let (mut content_start, mut language) = (0, String::new());
    let mut position = 0;
    for line in text.split('\n') {
        let line_end = position
            + if ascii {
                line.len()
            } else {
                line.chars().count()
            }
            + 1;
        let stripped = line.trim_matches(is_py_space);
        // Only lines starting with a fence character can open or close a block.
        if stripped.starts_with(['`', '~']) {
            match fence {
                None => {
                    if let Some(opened) = fence_open(stripped) {
                        fence = Some(opened);
                        content_start = line_end;
                        // The marker is ASCII, so its length in chars is also in bytes.
                        language = stripped[opened.1..]
                            .split(is_py_space)
                            .find(|word| !word.is_empty())
                            .unwrap_or("")
                            .to_string();
                    }
                }
                Some((marker, length)) => {
                    if is_fence_close(stripped, marker, length) {
                        blocks.push((content_start, position, std::mem::take(&mut language)));
                        fence = None;
                    }
                }
            }
        }
        position = line_end;
    }
    if fence.is_some() {
        let end = if ascii {
            text.len()
        } else {
            text.chars().count()
        };
        blocks.push((content_start, end, language));
    }
    blocks
}

fn strip_html_noise(text: &str, keep_blocks: bool) -> String {
    let mut lookups = Lookups::new(text);
    clean_pass(text, keep_blocks, &mut lookups, None)
}

/// One cleaning pass. With `record`, elements matched only by their attributes are
/// kept and the visible text the pass emits is recorded instead: the attribute guard
/// measures visible text with the same parser that does the removing.
fn clean_pass(
    text: &str,
    keep_blocks: bool,
    lookups: &mut Lookups,
    mut record: Option<&mut VisibleText>,
) -> String {
    let mut output = String::with_capacity(text.len());
    // Built by a recording pass the first time an attribute match needs checking.
    let mut visible: Option<VisibleText> = None;
    let mut index = 0;
    // Depth of open <pre> elements. Only the outermost one in structured mode gets a
    // fence, inserted when it closes so it can be sized over the whole block.
    let mut pre_depth = 0usize;
    // (output position of the opening fence, raw content start) of the outermost <pre>.
    let mut pre_open: Option<(usize, usize)> = None;
    // Language of the outermost <pre>, from its class or the first classed <code> in it.
    let mut pre_language: Option<String> = None;
    // Spans of the open <article> and <main> elements, innermost last.
    let mut content_regions: Vec<(usize, usize)> = Vec::new();

    while index < text.len() {
        let remaining = &text[index..];

        // Markdown code is copied verbatim so `a<b` or `List<T>` inside it survives.
        if pre_depth == 0 {
            if let Some(end) = lookups.markdown_code_end(index) {
                output.push_str(&text[index..end]);
                if let Some(recorder) = record.as_deref_mut() {
                    recorder.add(&text[index..end]);
                }
                index = end;
                continue;
            }
        }

        if remaining.starts_with('<') {
            if let Some(recorder) = record.as_deref_mut() {
                recorder.mark(index);
            }
            match parse_markup(lookups, index) {
                Some(Markup::Comment { end }) => {
                    output.push(' ');
                    index = end;
                    continue;
                }
                Some(Markup::Close { name, end }) => {
                    if let Some(recorder) = record.as_deref_mut() {
                        // Element ends are boundaries the guard measures to.
                        recorder.mark(end);
                    }
                    if name == "pre" && pre_depth > 0 {
                        pre_depth -= 1;
                        if !keep_blocks {
                            output.push(' ');
                        } else if pre_depth > 0 {
                            output.push('\n');
                        } else if let Some(open) = pre_open.take() {
                            let language = pre_language.take().unwrap_or_default();
                            let fence = insert_pre_fence(&mut output, text, open, index, &language);
                            output.push('\n');
                            push_fence(&mut output, fence);
                            output.push_str("\n\n");
                        }
                    } else {
                        push_separator(&mut output, &name, keep_blocks, pre_depth > 0);
                    }
                    index = end;
                    continue;
                }
                Some(Markup::Open {
                    name,
                    inner,
                    end,
                    self_closing,
                }) => {
                    // Attributes are only classified for tags that could be removed: an
                    // unclosable tag falls back to text, and reparsing the attributes of
                    // every such candidate nested in quotes would be quadratic.
                    if record.is_none() {
                        while content_regions
                            .last()
                            .is_some_and(|&(_, stop)| stop <= index)
                        {
                            content_regions.pop();
                        }
                        if (name == "article" || name == "main") && !self_closing {
                            if let Some(stop) = lookups.block_end(end, &name) {
                                content_regions.push((index, stop));
                            }
                        }
                    }
                    let removable = NOISE_TAGS.contains(&name.as_str()) || lookups.closable(&name);
                    let kind = removable.then(|| noise_kind(inner, &name, self_closing));
                    if let Some(kind) = kind.flatten() {
                        let close = lookups.block_end(end, &name);
                        // Unclosed script/style hides everything after it; other unclosed
                        // blocks hide nothing.
                        let block_end = close
                            .or_else(|| SCRIPT_TAGS.contains(&name.as_str()).then_some(text.len()));
                        // An attribute match never removes most of the page's visible text
                        // (e.g. a `Page-ad-margins` or `has-sidebar` wrapper around the
                        // whole article). Raw bytes would count scripts and markup.
                        let allowed = kind == NoiseKind::Tag
                            || (record.is_none()
                                && block_end.is_some_and(|stop| {
                                    visible
                                        .get_or_insert_with(|| {
                                            VisibleText::record(text, keep_blocks, lookups)
                                        })
                                        .minor_part(index, stop, content_regions.last().copied())
                                }));
                        if let (Some(stop), true) = (block_end, allowed) {
                            output.push_str(tag_separator(&name, keep_blocks));
                            index = stop;
                            continue;
                        }
                    }
                    if self_closing || is_structural(&name) || lookups.closed.contains(&name) {
                        if name == "pre" && !self_closing {
                            if !keep_blocks {
                                output.push(' ');
                            } else if pre_depth > 0 {
                                output.push('\n');
                            } else {
                                output.push_str("\n\n");
                                pre_open = Some((output.len(), end));
                                pre_language = code_language(inner);
                                output.push('\n');
                            }
                            pre_depth += 1;
                        } else {
                            if name == "code" && pre_open.is_some() && pre_language.is_none() {
                                pre_language = code_language(inner);
                            }
                            push_separator(&mut output, &name, keep_blocks, pre_depth > 0);
                        }
                        index = end;
                        continue;
                    }
                    // Not markup: comparisons such as `a<b and c>d` stay text.
                }
                None => {}
            }
        }

        // Plain text: copy through to the next byte that can start markup or code, or to
        // a line start (where a Markdown fence can open).
        let character = remaining
            .chars()
            .next()
            .expect("remaining text is not empty");
        let mut end = index + character.len_utf8();
        if character != '\n' {
            end = memchr::memchr3(b'<', b'`', b'\n', &text.as_bytes()[end..])
                .map_or(text.len(), |offset| end + offset);
            if text.as_bytes().get(end) == Some(&b'\n') {
                end += 1;
            }
        }
        output.push_str(&text[index..end]);
        if let Some(recorder) = record.as_deref_mut() {
            recorder.add(&text[index..end]);
        }
        index = end;
    }

    if let Some(open) = pre_open {
        // An unclosed <pre> is code through the end; it keeps only its opening fence.
        let language = pre_language.unwrap_or_default();
        insert_pre_fence(&mut output, text, open, text.len(), &language);
    }
    output
}

/// Language named by a `language-xxx` or `lang-xxx` class, keeping only characters that
/// are safe in a fence info string.
fn code_language(inner: &str) -> Option<String> {
    attributes(inner)
        .into_iter()
        .filter(|(name, _)| name == "class")
        .flat_map(|(_, value)| {
            decode_char_refs(&value)
                .split_whitespace()
                .filter_map(|token| {
                    token
                        .strip_prefix("language-")
                        .or_else(|| token.strip_prefix("lang-"))
                })
                .map(|language| {
                    language
                        .chars()
                        .filter(|c| c.is_ascii_alphanumeric() || "+-_#.".contains(*c))
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
        })
        .find(|language| !language.is_empty())
}

/// `value` with numeric character references and the named ones that can appear in a
/// language name (`&amp;`, `&plus;`, `&num;`, `&period;`, `&lowbar;`, `&hyphen;`)
/// decoded. Others are kept as written.
fn decode_char_refs(value: &str) -> String {
    let mut decoded = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(amp) = rest.find('&') {
        decoded.push_str(&rest[..amp]);
        rest = &rest[amp..];
        // Stopping at the next `&` keeps decoding linear in the value length.
        let reference = rest[1..]
            .find([';', '&'])
            .filter(|&stop| rest.as_bytes()[stop + 1] == b';')
            .map(|semi| &rest[1..semi + 1]);
        let character = reference.and_then(|name| {
            if let Some(number) = name.strip_prefix('#') {
                match number.strip_prefix(['x', 'X']) {
                    Some(hex) => u32::from_str_radix(hex, 16).ok(),
                    None => number.parse().ok(),
                }
                .and_then(char::from_u32)
            } else {
                match name {
                    "amp" => Some('&'),
                    "plus" => Some('+'),
                    "num" => Some('#'),
                    "period" => Some('.'),
                    "lowbar" => Some('_'),
                    "hyphen" => Some('-'),
                    _ => None,
                }
            }
        });
        match (character, reference) {
            (Some(character), Some(name)) => {
                decoded.push(character);
                rest = &rest[name.len() + 2..];
            }
            _ => {
                decoded.push('&');
                rest = &rest[1..];
            }
        }
    }
    decoded.push_str(rest);
    decoded
}

/// Insert the opening fence of the outermost `<pre>`, followed by `language`, at
/// `fence_at` in `output` and return its length: three backticks, or one more than the
/// longest backtick run in the block's raw content or in what was emitted for it (removed
/// markup can join runs).
fn insert_pre_fence(
    output: &mut String,
    text: &str,
    (fence_at, content_start): (usize, usize),
    content_end: usize,
    language: &str,
) -> usize {
    let longest = longest_backtick_run(&text[content_start..content_end])
        .max(longest_backtick_run(&output[fence_at..]));
    let fence = longest.max(2) + 1;
    let tail = output.split_off(fence_at);
    push_fence(output, fence);
    output.push_str(language);
    output.push_str(&tail);
    fence
}

fn push_fence(output: &mut String, length: usize) {
    output.extend(std::iter::repeat_n('`', length));
}

fn push_separator(output: &mut String, name: &str, keep_blocks: bool, in_pre: bool) {
    let separator = tag_separator(name, keep_blocks);
    // Inline tags inside <pre> (syntax highlighting) must not add spaces to code.
    let separator = if in_pre && separator == " " {
        ""
    } else {
        separator
    };
    // Adjacent line-level tags (e.g. `</li><li>`) must not stack into a paragraph break.
    if !(separator == "\n" && output.ends_with('\n')) {
        output.push_str(separator);
    }
}

enum Markup<'a> {
    Comment {
        end: usize,
    },
    Open {
        name: String,
        inner: &'a str,
        end: usize,
        self_closing: bool,
    },
    Close {
        name: String,
        end: usize,
    },
}

/// Parse `<...>` at `index` if it is shaped like markup: a comment, a declaration, or a
/// tag whose name is followed by whitespace, `/`, or `>` with no `<` before the `>`.
fn parse_markup<'a>(lookups: &mut Lookups<'a>, index: usize) -> Option<Markup<'a>> {
    let text = lookups.text;
    let rest = &text[index + 1..];
    if rest.starts_with("!--") {
        let end = text[index..]
            .find("-->")
            .map_or(text.len(), |offset| index + offset + 3);
        return Some(Markup::Comment { end });
    }
    if rest.starts_with('!') || rest.starts_with('?') {
        // Once a search finds no `>`, none follows any later `<` either: skip the rescan.
        if lookups.no_gt_from.is_some_and(|position| position <= index) {
            return None;
        }
        let Some(offset) = text[index..].find('>') else {
            lookups.no_gt_from = Some(index);
            return None;
        };
        let end = index + offset + 1;
        return Some(Markup::Comment { end });
    }

    let closing = rest.starts_with('/');
    let name_start = index + 1 + usize::from(closing);
    let name_len = tag_name_len(&text[name_start..]);
    if name_len == 0 {
        return None;
    }
    let after = text[name_start + name_len..].chars().next()?;
    if !(after.is_whitespace() || after == '/' || after == '>') {
        return None;
    }
    let end = lookups.tag_end(name_start + name_len)? + 1;
    let name = text[name_start..name_start + name_len].to_ascii_lowercase();
    if closing {
        return Some(Markup::Close { name, end });
    }
    let inner = &text[index + 1..end - 1];
    Some(Markup::Open {
        name,
        inner,
        end,
        self_closing: inner.trim_end().ends_with('/'),
    })
}

/// Indexes over the whole text, built once per clean, so finding where a tag, a noise
/// block, or a code span ends is a lookup instead of a rescan of the rest of the text.
/// Every query is O(log n) amortized, so cleaning is O(n log n) on any input.
struct Lookups<'a> {
    text: &'a str,
    /// Lowercase names of every closing tag in the text.
    closed: HashSet<String>,
    /// Names of closing tags with whitespace after the `<`; computed on first use.
    spaced_closes: Option<HashSet<String>>,
    /// A position with no `>` after it, once a declaration search has found one.
    no_gt_from: Option<usize>,
    /// Bytes scanned by direct searches so far. Normal documents finish with direct
    /// searches; once they pass `direct_limit` (hostile input that rescans), the indexes
    /// below are built and every later search is an O(log n) lookup.
    direct_scanned: usize,
    direct_limit: usize,
    tag_index: Option<TagIndex>,
    /// `tag_end` result for each scan start and each position after a closing quote.
    tag_ends: HashMap<usize, Option<usize>>,
    /// Opening and closing tags tokenized so far, in order, and where tokenizing resumes.
    tags: Vec<Tag>,
    tags_scanned: usize,
    /// End of the Markdown code and of the script/style text the tag stream is in, and
    /// its `<pre>` depth (Markdown is not code inside `<pre>`).
    code_until: usize,
    raw_text_until: usize,
    tag_pre_depth: usize,
    blocks: Option<HashMap<String, NameTokens>>,
    code_runs: Option<CodeRuns>,
}

/// Visible text emitted by a recording cleaning pass: non-whitespace characters, with
/// character references counted as the character they decode to. `positions` holds
/// every markup start the pass reached, in order, and `counts` the visible characters
/// emitted before it, so the visible text between two tag boundaries is a lookup.
#[derive(Default)]
struct VisibleText {
    positions: Vec<usize>,
    counts: Vec<usize>,
    total: usize,
}

impl VisibleText {
    fn record(text: &str, keep_blocks: bool, lookups: &mut Lookups) -> Self {
        let mut visible = Self::default();
        clean_pass(text, keep_blocks, lookups, Some(&mut visible));
        visible
    }

    fn mark(&mut self, position: usize) {
        self.positions.push(position);
        self.counts.push(self.total);
    }

    fn add(&mut self, emitted: &str) {
        self.total += visible_chars(emitted);
    }

    /// Whether the recording pass reached a markup boundary at `position`.
    fn reached(&self, position: usize) -> bool {
        self.positions.binary_search(&position).is_ok()
    }

    /// Visible characters emitted before `position`.
    fn before(&self, position: usize) -> usize {
        match self.positions.partition_point(|&mark| mark <= position) {
            0 => 0,
            index => self.counts[index - 1],
        }
    }

    /// Whether the element spanning `[start, end)` holds at most half of the visible
    /// text, and at most half of that of the innermost enclosing `<article>` or `<main>`
    /// (`within`), so removing it for its attributes cannot drop the main content.
    /// A boundary the pass never reached (a closing tag inside Markdown code, say) cannot
    /// be measured, so the element is kept.
    fn minor_part(&self, start: usize, end: usize, within: Option<(usize, usize)>) -> bool {
        if !self.reached(start) || !self.reached(end) {
            return false;
        }
        let part = (self.before(end) - self.before(start)) * 2;
        part <= self.total
            && within.is_none_or(|(outer_start, outer_end)| {
                self.reached(outer_start)
                    && self.reached(outer_end)
                    && part <= self.before(outer_end) - self.before(outer_start)
            })
    }
}

/// Non-whitespace characters of cleaned text, counting a character reference as the
/// character it decodes to (`&amp;` as one, `&nbsp;` or `&#160;` as none), the way the
/// Python side decodes references after cleaning.
fn visible_chars(text: &str) -> usize {
    if text.is_ascii() && !text.contains('&') {
        return text
            .bytes()
            .filter(|byte| !byte.is_ascii_whitespace())
            .count();
    }
    let mut count = 0;
    let mut rest = text;
    while let Some(character) = rest.chars().next() {
        if character == '&' {
            if let Some((length, space)) = reference(rest) {
                count += usize::from(!space);
                rest = &rest[length..];
                continue;
            }
        }
        count += usize::from(!character.is_whitespace());
        rest = &rest[character.len_utf8()..];
    }
    count
}

/// HTML5 named references that decode to whitespace; names are case-sensitive.
const SPACE_REFERENCES: [&str; 16] = [
    "MediumSpace;",
    "NewLine;",
    "NonBreakingSpace;",
    "Tab;",
    "ThickSpace;",
    "ThinSpace;",
    "VeryThinSpace;",
    "emsp13;",
    "emsp14;",
    "emsp;",
    "ensp;",
    "hairsp;",
    "nbsp;",
    "numsp;",
    "puncsp;",
    "thinsp;",
];

/// Length of a character reference at the start of `text` (which starts with `&`) and
/// whether it decodes to whitespace. Numeric references may omit the `;`, and `&nbsp`
/// is decoded without one, as by Python's `html.unescape`.
fn reference(text: &str) -> Option<(usize, bool)> {
    let body = &text[1..];
    if let Some(numeric) = body.strip_prefix('#') {
        let (digits, radix, prefix) = match numeric.strip_prefix(['x', 'X']) {
            Some(hex) => (hex, 16, 2),
            None => (numeric, 10, 1),
        };
        let length = digits
            .bytes()
            .take_while(|byte| (*byte as char).is_digit(radix))
            .count();
        if length == 0 {
            return None;
        }
        // Leading zeros do not change the value; longer values are out of range.
        let value = digits[..length].trim_start_matches('0');
        let space = value.len() <= 8
            && u32::from_str_radix(if value.is_empty() { "0" } else { value }, radix)
                .ok()
                .and_then(char::from_u32)
                .is_some_and(char::is_whitespace);
        let semicolon = usize::from(digits[length..].starts_with(';'));
        return Some((1 + prefix + length + semicolon, space));
    }
    if let Some(name) = SPACE_REFERENCES.iter().find(|name| body.starts_with(*name)) {
        return Some((1 + name.len(), true));
    }
    if body.starts_with("nbsp") {
        return Some((5, true));
    }
    let end = body.bytes().take(32).position(|byte| byte == b';')?;
    (end > 0 && body[..end].bytes().all(|byte| byte.is_ascii_alphanumeric()))
        .then_some((end + 2, false))
}

struct Tag {
    start: usize,
    end: usize,
    /// Byte range of the tag name.
    name: (usize, usize),
    /// +1 for an opening tag, -1 for a closing tag.
    delta: i8,
}

/// Bytes of direct searching allowed per byte of text (plus a floor) before switching to
/// indexes. Only speed depends on it: both ways give the same results.
const DIRECT_SCAN_FACTOR: usize = 4;
const DIRECT_SCAN_FLOOR: usize = 1 << 16;

struct TagIndex {
    /// Where an attribute scan outside quotes stops (`<`, `>`) or opens a quote (`"` or
    /// `'` after `=`, ignoring whitespace).
    events: Vec<usize>,
    double_quotes: Vec<usize>,
    single_quotes: Vec<usize>,
}

/// Opening (+1) and closing (-1) tags of one name, in document order.
struct NameTokens {
    starts: Vec<usize>,
    ends: Vec<usize>,
    deltas: Vec<i8>,
    /// For each token index `i`, the first `m > i` whose depth (sum of deltas before `m`)
    /// is below depth `i`, i.e. one past the close that balances a block opened before
    /// token `i`. Built on first use.
    next_lower: Vec<usize>,
}

struct CodeRuns {
    /// Starts of maximal backtick runs, by run length.
    by_length: HashMap<usize, Vec<usize>>,
    /// Positions of `\n\n`.
    paragraph_breaks: Vec<usize>,
}

/// `tag_end` by scanning forward, and the number of bytes scanned.
fn tag_end_direct(text: &str, from: usize) -> (Option<usize>, usize) {
    let mut quote: Option<u8> = None;
    let mut after_equals = false;
    let bytes = &text.as_bytes()[from..];
    for (offset, byte) in bytes.iter().copied().enumerate() {
        match quote {
            Some(open) if byte == open => quote = None,
            Some(_) => {}
            None => match byte {
                b'>' => return (Some(from + offset), offset + 1),
                b'<' => return (None, offset + 1),
                b'"' | b'\'' if after_equals => quote = Some(byte),
                _ => {}
            },
        }
        if quote.is_none() && !byte.is_ascii_whitespace() {
            after_equals = byte == b'=';
        }
    }
    (None, bytes.len())
}

/// `code_span_end` by scanning forward, and the number of bytes scanned.
fn code_span_end_direct(text: &str, index: usize, run: usize) -> (Option<usize>, usize) {
    let mut position = index + run;
    loop {
        let Some(offset) = text[position..].find('`') else {
            return (None, text.len() - index);
        };
        let start = position + offset;
        if text[position..start].contains("\n\n") {
            return (None, start - index);
        }
        let length = text[start..].len() - text[start..].trim_start_matches('`').len();
        if length == run {
            return (Some(start + run), start + run - index);
        }
        position = start + length;
    }
}

fn first_at_or_after(sorted: &[usize], position: usize) -> Option<usize> {
    sorted
        .get(sorted.partition_point(|&value| value < position))
        .copied()
}

impl TagIndex {
    fn new(text: &str) -> Self {
        let mut events = Vec::new();
        let mut double_quotes = Vec::new();
        let mut single_quotes = Vec::new();
        let mut after_equals = false;
        for (position, byte) in text.bytes().enumerate() {
            match byte {
                b'<' | b'>' => events.push(position),
                b'"' | b'\'' => {
                    if after_equals {
                        events.push(position);
                    }
                    if byte == b'"' {
                        double_quotes.push(position);
                    } else {
                        single_quotes.push(position);
                    }
                }
                _ => {}
            }
            if !byte.is_ascii_whitespace() {
                after_equals = byte == b'=';
            }
        }
        Self {
            events,
            double_quotes,
            single_quotes,
        }
    }
}

impl<'a> Lookups<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            closed: closing_tag_names(text),
            spaced_closes: None,
            no_gt_from: None,
            direct_scanned: 0,
            direct_limit: DIRECT_SCAN_FACTOR * text.len() + DIRECT_SCAN_FLOOR,
            tag_index: None,
            tag_ends: HashMap::new(),
            tags: Vec::new(),
            tags_scanned: 0,
            code_until: 0,
            raw_text_until: 0,
            tag_pre_depth: 0,
            blocks: None,
            code_runs: None,
        }
    }

    /// Whether a closing tag named `name` can exist, i.e. `block_end` can find one: `<`,
    /// optional whitespace, `/`, then the name.
    fn closable(&mut self, name: &str) -> bool {
        if self.closed.contains(name) {
            return true;
        }
        let text = self.text;
        // Names closed only with whitespace after the `<`, collected on first use.
        self.spaced_closes
            .get_or_insert_with(|| {
                let mut names = HashSet::new();
                let mut position = 0;
                while let Some(offset) = text[position..].find('<') {
                    position += offset + 1;
                    if !text[position..].starts_with(char::is_whitespace) {
                        continue;
                    }
                    if let Some(rest) = text[position..].trim_start().strip_prefix('/') {
                        let len = tag_name_len(rest);
                        if len > 0 {
                            names.insert(rest[..len].to_ascii_lowercase());
                        }
                    }
                }
                names
            })
            .contains(name)
    }

    /// Counts a direct search of `bytes` bytes; true once indexes should take over.
    fn charge(&mut self, bytes: usize) -> bool {
        self.direct_scanned += bytes;
        self.direct_scanned > self.direct_limit
    }

    /// Index of the `>` ending a tag whose attributes start at `from`. Quoted attribute
    /// values may contain `<` and `>`; an unquoted `<` means this is not a tag.
    ///
    /// `text[from - 1]` must not be whitespace or `=` (it is a tag name byte or `<`), so
    /// whether a quote opens depends only on its position, and the result only on `from`.
    fn tag_end(&mut self, from: usize) -> Option<usize> {
        if self.tag_index.is_none() {
            let (result, scanned) = tag_end_direct(self.text, from);
            if self.charge(scanned) {
                self.tag_index = Some(TagIndex::new(self.text));
            }
            return result;
        }
        let bytes = self.text.as_bytes();
        let index = self.tag_index.as_ref()?;
        // Fast path for tags without quoted attributes: nothing worth remembering.
        let first = first_at_or_after(&index.events, from)?;
        match bytes[first] {
            b'>' => return Some(first),
            b'<' => return None,
            _ => {}
        }
        let mut visited = Vec::new();
        let mut position = from;
        let result = loop {
            if let Some(&known) = self.tag_ends.get(&position) {
                break known;
            }
            visited.push(position);
            let Some(event) = first_at_or_after(&index.events, position) else {
                break None;
            };
            let quotes = match bytes[event] {
                b'>' => break Some(event),
                b'<' => break None,
                b'"' => &index.double_quotes,
                _ => &index.single_quotes,
            };
            let Some(close) = first_at_or_after(quotes, event + 1) else {
                break None;
            };
            position = close + 1;
        };
        for position in visited {
            self.tag_ends.insert(position, result);
        }
        result
    }

    /// End of the noise block whose opening tag `tag` ends at `start`: just past the
    /// closing tag that balances it.
    fn block_end(&mut self, start: usize, tag: &str) -> Option<usize> {
        let text = self.text;
        if SCRIPT_TAGS.contains(&tag) {
            // Raw-text elements end at the first closing tag; their content is not parsed
            // as markup.
            let close_prefix = format!("</{}", tag);
            let close_start = find_ascii_case_insensitive(text, start, &close_prefix)?;
            let close_end_offset = text[close_start..].find('>')?;
            return Some(close_start + close_end_offset + 1);
        }
        if self.blocks.is_none() {
            // Direct search over the tag stream; nested or unclosed blocks that would make
            // repeated searches expensive switch to the per-name index.
            let found = self.block_end_direct(start, tag);
            if !self.charge(found.1) {
                return found.0;
            }
            self.blocks = Some(self.group_tags());
        }
        let tokens = self.blocks.as_mut()?.get_mut(tag)?;
        if tokens.next_lower.is_empty() {
            tokens.next_lower = next_lower_depth(&tokens.deltas);
        }
        let first = tokens.starts.partition_point(|&position| position < start);
        let past_close = tokens.next_lower[first];
        (past_close != usize::MAX).then(|| tokens.ends[past_close - 1])
    }

    /// `block_end` by walking the tag stream from `start`, and the bytes walked.
    fn block_end_direct(&mut self, start: usize, tag: &str) -> (Option<usize>, usize) {
        while self.tags.last().is_none_or(|last| last.start < start) && self.next_tag() {}
        let mut next = self.tags.partition_point(|token| token.start < start);
        let mut depth = 1isize;
        loop {
            if next == self.tags.len() && !self.next_tag() {
                return (None, self.text.len() - start);
            }
            let token = &self.tags[next];
            if self.text[token.name.0..token.name.1].eq_ignore_ascii_case(tag) {
                depth += isize::from(token.delta);
                if depth == 0 {
                    return (Some(token.end), token.end - start);
                }
            }
            next += 1;
        }
    }

    /// Tokenize the next opening or closing tag into `tags`, skipping comments, bare
    /// `<`, declarations, and self-closing tags (which never change nesting depth).
    /// Returns false at the end of the text.
    ///
    /// Tags inside Markdown code and script/style text are still tokenized, but `<!--`
    /// there is text, as it is for the cleaning loop, so it cannot hide later tags.
    fn next_tag(&mut self) -> bool {
        let text = self.text;
        let bytes = text.as_bytes();
        while self.tags_scanned < text.len() {
            let position = self.tags_scanned;
            let in_code = position < self.code_until || position < self.raw_text_until;
            if !in_code && self.tag_pre_depth == 0 {
                if let Some(end) = self.markdown_code_end(position) {
                    self.code_until = end;
                }
            }
            if bytes[position] != b'<' {
                // Skip to the next `<` or backtick, or to the next line start.
                self.tags_scanned = if bytes[position] == b'\n' {
                    position + 1
                } else {
                    bytes[position + 1..]
                        .iter()
                        .position(|byte| matches!(byte, b'<' | b'`' | b'\n'))
                        .map_or(text.len(), |offset| {
                            let next = position + 1 + offset;
                            next + usize::from(bytes[next] == b'\n')
                        })
                };
                continue;
            }
            let tag_start = position;
            let in_code = tag_start < self.code_until || tag_start < self.raw_text_until;
            if !in_code && text[tag_start..].starts_with("<!--") {
                self.tags_scanned = text[tag_start..]
                    .find("-->")
                    .map_or(text.len(), |offset| tag_start + offset + 3);
                continue;
            }
            // Quoted attribute values may contain `<` and `>`; a bare `<` is not a tag.
            let Some(tag_end) = self.tag_end(tag_start + 1) else {
                self.tags_scanned = tag_start + 1;
                continue;
            };
            self.tags_scanned = tag_end + 1;
            let inner_start = tag_start + 1;
            let inner = &text[inner_start..tag_end];
            let trimmed = inner.trim_start();
            let offset = inner_start + inner.len() - trimmed.len();
            let (name, delta) = if let Some(rest) = trimmed.strip_prefix('/') {
                let name = rest.split(|c: char| c.is_whitespace() || c == '>').next();
                ((offset + 1, name.unwrap_or("").len()), -1)
            } else if trimmed.starts_with(['!', '?']) || trimmed.trim_end().ends_with('/') {
                continue;
            } else {
                let name = trimmed
                    .split(|c: char| c.is_whitespace() || c == '/' || c == '>')
                    .next();
                ((offset, name.unwrap_or("").len()), 1)
            };
            if name.1 == 0 {
                continue;
            }
            let name_text = &text[name.0..name.0 + name.1];
            if name_text.eq_ignore_ascii_case("pre") {
                self.tag_pre_depth = if delta > 0 {
                    self.tag_pre_depth + 1
                } else {
                    self.tag_pre_depth.saturating_sub(1)
                };
            }
            let raw_text = SCRIPT_TAGS
                .iter()
                .find(|tag| name_text.eq_ignore_ascii_case(tag));
            if let (Some(tag), true) = (raw_text, delta > 0 && tag_end >= self.raw_text_until) {
                // Script/style text runs to the first closing tag, as the cleaning loop
                // removes it.
                self.raw_text_until =
                    find_ascii_case_insensitive(text, tag_end + 1, &format!("</{tag}"))
                        .unwrap_or(text.len());
            }
            self.tags.push(Tag {
                start: tag_start,
                end: tag_end + 1,
                name: (name.0, name.0 + name.1),
                delta,
            });
            return true;
        }
        self.tags_scanned = text.len();
        false
    }

    /// Every opening and closing tag in the text, grouped by lowercase name.
    fn group_tags(&mut self) -> HashMap<String, NameTokens> {
        while self.next_tag() {}
        let mut names: HashMap<String, NameTokens> = HashMap::new();
        for token in &self.tags {
            let name = self.text[token.name.0..token.name.1].to_ascii_lowercase();
            let tokens = names.entry(name).or_insert_with(|| NameTokens {
                starts: Vec::new(),
                ends: Vec::new(),
                deltas: Vec::new(),
                next_lower: Vec::new(),
            });
            tokens.starts.push(token.start);
            tokens.ends.push(token.end);
            tokens.deltas.push(token.delta);
        }
        names
    }

    /// End of the Markdown code (a fenced block at a line start, or an unescaped inline
    /// code span) starting at `index`, copied verbatim by the cleaning loop.
    fn markdown_code_end(&mut self, index: usize) -> Option<usize> {
        let text = self.text;
        let at_line_start = index == 0 || text.as_bytes()[index - 1] == b'\n';
        // A fence line starts with a backtick or tilde after any indentation; checking
        // that first avoids scanning every line to its end.
        if at_line_start
            && text[index..]
                .chars()
                .find(|c| !c.is_whitespace() || *c == '\n')
                .is_some_and(|c| c == '`' || c == '~')
        {
            if let Some(end) = markdown_fence_end(text, index) {
                return Some(end);
            }
        }
        let remaining = &text[index..];
        if !remaining.starts_with('`') {
            return None;
        }
        // Only backticks need the escape check, so each backslash run is scanned at most
        // once.
        let backslashes = text[..index]
            .bytes()
            .rev()
            .take_while(|byte| *byte == b'\\')
            .count();
        if backslashes % 2 == 1 {
            return None;
        }
        let run = remaining.len() - remaining.trim_start_matches('`').len();
        Some(self.code_span_end(index, run).unwrap_or(index + run))
    }

    /// End of an inline code span opened by a run of `run` backticks at `index`, if it
    /// closes with a run of the same length before the paragraph ends.
    fn code_span_end(&mut self, index: usize, run: usize) -> Option<usize> {
        let text = self.text;
        if self.code_runs.is_none() {
            let (result, scanned) = code_span_end_direct(text, index, run);
            if self.charge(scanned) {
                self.code_runs = Some(CodeRuns::new(text));
            }
            return result;
        }
        let runs = self.code_runs.get_or_insert_with(|| CodeRuns::new(text));
        let from = index + run;
        let close = first_at_or_after(runs.by_length.get(&run)?, from)?;
        let paragraph_ends = first_at_or_after(&runs.paragraph_breaks, from)
            .is_some_and(|position| position + 2 <= close);
        (!paragraph_ends).then_some(close + run)
    }
}

impl CodeRuns {
    fn new(text: &str) -> Self {
        let bytes = text.as_bytes();
        let mut by_length: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut paragraph_breaks = Vec::new();
        let mut position = 0;
        while position < bytes.len() {
            if bytes[position] == b'`' {
                let start = position;
                while position < bytes.len() && bytes[position] == b'`' {
                    position += 1;
                }
                by_length.entry(position - start).or_default().push(start);
                continue;
            }
            if bytes[position] == b'\n' && bytes.get(position + 1) == Some(&b'\n') {
                paragraph_breaks.push(position);
            }
            position += 1;
        }
        Self {
            by_length,
            paragraph_breaks,
        }
    }
}

/// `result[i]` is the first `m > i` with `depth[m] < depth[i]`, or `usize::MAX`, where
/// `depth[k]` is the sum of `deltas[..k]` (so `result` has `deltas.len() + 1` entries).
fn next_lower_depth(deltas: &[i8]) -> Vec<usize> {
    let mut depth = Vec::with_capacity(deltas.len() + 1);
    depth.push(0i64);
    for &delta in deltas {
        depth.push(depth[depth.len() - 1] + i64::from(delta));
    }
    let mut result = vec![usize::MAX; depth.len()];
    let mut stack: Vec<usize> = Vec::new();
    for i in (0..depth.len()).rev() {
        while stack.last().is_some_and(|&top| depth[top] >= depth[i]) {
            stack.pop();
        }
        if let Some(&top) = stack.last() {
            result[i] = top;
        }
        stack.push(i);
    }
    result
}

/// Longest run of backticks in `text`, counting encoded backticks: entities are decoded
/// after cleaning.
fn longest_backtick_run(text: &str) -> usize {
    const ENTITIES: [&str; 5] = ["&#96;", "&#096;", "&#x60;", "&#X60;", "&grave;"];
    let (mut longest, mut run, mut position) = (0, 0, 0);
    while position < text.len() {
        let rest = &text[position..];
        let width = if rest.starts_with('`') {
            1
        } else if rest.starts_with('&') {
            ENTITIES
                .iter()
                .find(|entity| rest.starts_with(*entity))
                .map_or(0, |entity| entity.len())
        } else {
            0
        };
        if width == 0 {
            run = 0;
            position += rest.chars().next().map_or(1, char::len_utf8);
            continue;
        }
        run += 1;
        longest = longest.max(run);
        position += width;
    }
    longest
}

/// Length of a tag name at the start of `text`: an ASCII letter, then letters, digits,
/// `-`, or `:`.
fn tag_name_len(text: &str) -> usize {
    let mut chars = text.char_indices();
    match chars.next() {
        Some((_, c)) if c.is_ascii_alphabetic() => {}
        _ => return 0,
    }
    chars
        .find(|(_, c)| !(c.is_ascii_alphanumeric() || *c == '-' || *c == ':'))
        .map_or(text.len(), |(offset, _)| offset)
}

/// Lowercase names of every closing tag in the text, used to tell real inline tags
/// (`<b>bold</b>`) from text that only looks like one (`a<b and c>d`).
fn closing_tag_names(text: &str) -> HashSet<String> {
    let mut names = HashSet::new();
    let mut position = 0;
    // Single-byte search (memchr) for `<`, then check for `/`: much cheaper than a
    // two-byte substring search over the whole text.
    while let Some(offset) = text[position..].find('<') {
        position += offset + 1;
        if text.as_bytes().get(position) != Some(&b'/') {
            continue;
        }
        let start = position + 1;
        let len = tag_name_len(&text[start..]);
        if len > 0 {
            names.insert(text[start..start + len].to_ascii_lowercase());
        }
        position = start;
    }
    names
}

/// Void, optional-end, and block-level elements count as markup even when unclosed.
fn is_structural(name: &str) -> bool {
    const ELEMENTS: [&str; 58] = [
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "source",
        "track",
        "wbr",
        "html",
        "head",
        "body",
        "p",
        "li",
        "dt",
        "dd",
        "tr",
        "td",
        "th",
        "thead",
        "tbody",
        "tfoot",
        "colgroup",
        "option",
        "optgroup",
        "div",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "ul",
        "ol",
        "dl",
        "table",
        "section",
        "article",
        "header",
        "footer",
        "nav",
        "aside",
        "main",
        "pre",
        "blockquote",
        "figure",
        "figcaption",
        "form",
        "title",
        "noscript",
        "script",
        "style",
        "template",
        "svg",
    ];
    ELEMENTS.contains(&name)
}

/// End of a fenced code block starting at the line beginning at `index`, if it is
/// closed.
fn markdown_fence_end(text: &str, index: usize) -> Option<usize> {
    let first_end = text[index..].find('\n').map_or(text.len(), |o| index + o);
    let (marker, length) = fence_open(text[index..first_end].trim())?;
    let mut position = first_end;
    while position < text.len() {
        let line_start = position + 1;
        let line_end = text[line_start.min(text.len())..]
            .find('\n')
            .map_or(text.len(), |o| line_start + o);
        if line_start >= text.len() {
            break;
        }
        if is_fence_close(text[line_start..line_end].trim(), marker, length) {
            return Some(line_end);
        }
        position = line_end;
    }
    // An unclosed fence is code through the end of the document.
    Some(text.len())
}

fn tag_separator(tag: &str, keep_blocks: bool) -> &'static str {
    if !keep_blocks {
        return " ";
    }

    let name = tag
        .trim_start()
        .trim_start_matches('/')
        .split(|character: char| character.is_whitespace() || character == '/' || character == '>')
        .next()
        .unwrap_or("");

    const LINE_TAGS: [&str; 4] = ["br", "li", "tr", "dt"];
    const BLOCK_TAGS: [&str; 22] = [
        "p",
        "div",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "ul",
        "ol",
        "table",
        "section",
        "article",
        "header",
        "footer",
        "nav",
        "aside",
        "main",
        "pre",
        "blockquote",
        "hr",
        "dl",
    ];

    if LINE_TAGS.iter().any(|t| name.eq_ignore_ascii_case(t)) {
        "\n"
    } else if BLOCK_TAGS.iter().any(|t| name.eq_ignore_ascii_case(t)) {
        "\n\n"
    } else {
        " "
    }
}

const SCRIPT_TAGS: [&str; 2] = ["script", "style"];
const NOISE_TAGS: [&str; 7] = [
    "script", "style", "noscript", "template", "svg", "nav", "footer",
];
/// class/id/aria-label tokens that mark page chrome rather than content.
const BOILERPLATE_TOKENS: [&str; 23] = [
    "cookie",
    "cookies",
    "consent",
    "gdpr",
    "newsletter",
    "subscribe",
    "related",
    "share",
    "sharing",
    "social",
    "advert",
    "advertisement",
    "ad",
    "ads",
    "sponsor",
    "sponsored",
    "promo",
    "popup",
    "modal",
    "breadcrumb",
    "breadcrumbs",
    "sidebar",
    "toc",
];
const BOILERPLATE_ROLES: [&str; 6] = [
    "navigation",
    "banner",
    "contentinfo",
    "search",
    "dialog",
    "alertdialog",
];
/// Docs sites render notes and warnings as `<aside>`; those are content.
const CALLOUT_TOKENS: [&str; 14] = [
    "note",
    "notice",
    "tip",
    "tips",
    "hint",
    "info",
    "important",
    "warning",
    "caution",
    "danger",
    "alert",
    "callout",
    "admonition",
    "example",
];
/// Never removed for their attributes, so a page-level class cannot drop the page.
const PROTECTED_TAGS: [&str; 4] = ["html", "body", "main", "article"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum NoiseKind {
    /// Always-noise element such as `<script>` or `<nav>`.
    Tag,
    /// Element classified as boilerplate by its attributes.
    Attributes,
}

fn noise_kind(inner: &str, name: &str, self_closing: bool) -> Option<NoiseKind> {
    if self_closing {
        return None;
    }
    if NOISE_TAGS.contains(&name) {
        return Some(NoiseKind::Tag);
    }
    if PROTECTED_TAGS.contains(&name) {
        return None;
    }

    let mut tokens = Vec::new();
    let mut boilerplate_role = false;
    for (attribute, value) in attributes(inner) {
        match attribute.as_str() {
            "role" => {
                boilerplate_role |= BOILERPLATE_ROLES.contains(&value.trim());
                // role="note" / "doc-tip" mark callouts.
                tokens.extend(
                    value
                        .split(|c: char| !c.is_ascii_alphanumeric())
                        .filter(|token| !token.is_empty())
                        .map(str::to_string),
                );
            }
            "class" | "id" | "aria-label" => tokens.extend(
                value
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .filter(|token| !token.is_empty())
                    .map(str::to_string),
            ),
            _ => {}
        }
    }

    let has = |list: &[&str]| tokens.iter().any(|token| list.contains(&token.as_str()));
    let noise = if name == "aside" {
        !has(&CALLOUT_TOKENS)
    } else {
        boilerplate_role || has(&BOILERPLATE_TOKENS)
    };
    noise.then_some(NoiseKind::Attributes)
}

/// Lowercased `(name, value)` attribute pairs of a tag's inner text.
fn attributes(inner: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut rest = inner
        .trim_start()
        .trim_start_matches(|c: char| !c.is_whitespace() && c != '/' && c != '>');

    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == '/');
        let name_len = rest
            .find(|c: char| c.is_whitespace() || c == '=' || c == '/')
            .unwrap_or(rest.len());
        if name_len == 0 {
            break;
        }
        let name = rest[..name_len].to_ascii_lowercase();
        rest = rest[name_len..].trim_start();
        let mut value = String::new();
        if let Some(after) = rest.strip_prefix('=') {
            let after = after.trim_start();
            if let Some(quote) = after.chars().next().filter(|c| *c == '"' || *c == '\'') {
                let body = &after[1..];
                let close = body.find(quote).unwrap_or(body.len());
                value = body[..close].to_ascii_lowercase();
                rest = body.get(close + 1..).unwrap_or("");
            } else {
                let stop = after.find(char::is_whitespace).unwrap_or(after.len());
                value = after[..stop].to_ascii_lowercase();
                rest = &after[stop..];
            }
        }
        pairs.push((name, value));
    }
    pairs
}

fn find_ascii_case_insensitive(haystack: &str, start: usize, needle: &str) -> Option<usize> {
    let haystack_bytes = haystack.as_bytes();
    let needle_bytes = needle.as_bytes();

    if needle_bytes.is_empty() || start >= haystack_bytes.len() {
        return None;
    }

    haystack_bytes[start..]
        .windows(needle_bytes.len())
        .position(|window| {
            window
                .iter()
                .zip(needle_bytes.iter())
                .all(|(left, right)| left.eq_ignore_ascii_case(right))
        })
        .map(|relative_position| start + relative_position)
}

#[cfg(test)]
mod tests {
    use super::{clean_text, clean_text_structured, code_blocks};

    #[test]
    fn code_blocks_report_code_point_offsets_and_language() {
        let text = "é\n```py x\nprint()\n```\n~~~\nopen";
        assert_eq!(
            code_blocks(text),
            vec![(10, 18, "py".to_string()), (26, 30, String::new())]
        );
    }

    #[test]
    fn pre_code_class_sets_the_fence_language() {
        for (source, fence) in [
            (
                "<pre><code class=\"hljs language-python\">x = 1</code></pre>",
                "```python",
            ),
            ("<pre class=\"lang-c++\"><code>x++;</code></pre>", "```c++"),
            (
                "<pre><code class=\"language-a`b<c\">x</code></pre>",
                "```abc",
            ),
            ("<pre><code class=\"highlight\">x</code></pre>", "```\n"),
            (
                "<pre><code class=\"language-c&#43;&#x2B; lang-x\">x</code></pre>",
                "```c++\n",
            ),
            (
                "<pre><code class=\"language-c&num;&amp;&bogus;\">x</code></pre>",
                "```c#bogus\n",
            ),
        ] {
            let cleaned = clean_text_structured(source);

            assert!(cleaned.starts_with(fence), "{cleaned:?}");
        }
        let cleaned =
            clean_text_structured("<pre><code class=\"language-rust\">fn f() {}</code></pre>");
        assert_eq!(code_blocks(&cleaned)[0].2, "rust");
    }

    #[test]
    fn many_ampersands_in_a_class_are_linear() {
        // Quadratic decoding takes about a minute on this input; linear takes well under a
        // second. assert_fast's generous bound keeps the test stable on busy CI runners.
        let source = format!(
            "<pre><code class=\"language-python {}\">x</code></pre>",
            "&".repeat(2_000_000)
        );

        assert!(clean_text_structured(&source).starts_with("```python"));
        assert_fast(&source, clean_text_structured);
    }

    #[test]
    fn structured_clean_keeps_paragraph_breaks_for_markdown() {
        let source = "# Title\n\n\n\nFirst   para\nline two\n\n```\ncode  here\n```";

        assert_eq!(
            clean_text_structured(source),
            "# Title\n\nFirst para\nline two\n\n```\ncode  here\n```"
        );
    }

    #[test]
    fn structured_clean_keeps_code_indentation() {
        let source = "Intro   text\n\n```python\ndef f():\n    if x:\n\n        return 1   \n```\n\nAfter   text";

        assert_eq!(
            clean_text_structured(source),
            "Intro text\n\n```python\ndef f():\n    if x:\n\n        return 1\n```\n\nAfter text"
        );
    }

    #[test]
    fn html_pre_becomes_fenced_code_without_highlighting_spaces() {
        let source = "<p>Example</p><pre><code><span>def</span> f():\n    <span>return</span> a<span>.</span>b</code></pre><p>Done</p>";

        assert_eq!(
            clean_text_structured(source),
            "Example\n\n```\ndef f():\n    return a.b\n```\n\nDone"
        );
    }

    #[test]
    fn comparisons_and_generics_are_not_tags() {
        assert_eq!(clean_text("if a<b and c>d then x"), "if a<b and c>d then x");
        assert_eq!(clean_text("x < 3 and y > 2"), "x < 3 and y > 2");
        assert_eq!(
            clean_text("List<String> and Array<object>"),
            "List<String> and Array<object>"
        );
        assert_eq!(clean_text("<p>a <b>bold</b> word</p>"), "a bold word");
    }

    #[test]
    fn markdown_code_is_never_tag_stripped() {
        let source = "Use `a<b>c` here.\n\n```\nif a<b and c>d:\n    pass\n```";

        assert_eq!(
            clean_text_structured(source),
            "Use `a<b>c` here.\n\n```\nif a<b and c>d:\n    pass\n```"
        );
    }

    #[test]
    fn boilerplate_attributes_and_asides_are_dropped_but_callouts_kept() {
        let source = concat!(
            "<div class=\"cookie-banner\">We use cookies</div>",
            "<p>Real content here for the article body.</p>",
            "<aside class=\"related-posts\">Related posts</aside>",
            "<aside>Sidebar promo</aside>",
            "<aside aria-label=\"Note\" class=\"callout\">Keep tokens secret.</aside>",
            "<section id=\"newsletter\">Subscribe now</section>",
            "<div role=\"dialog\">Sign up</div>"
        );

        assert_eq!(
            clean_text(source),
            "Real content here for the article body. Keep tokens secret."
        );
    }

    #[test]
    fn pre_fence_is_longer_than_backtick_runs_inside() {
        let source = "<pre>```python\n    x = 1\n```</pre><p>After</p>";

        assert_eq!(
            clean_text_structured(source),
            "````\n```python\n    x = 1\n```\n````\n\nAfter"
        );
    }

    #[test]
    fn angle_brackets_in_quoted_attributes_do_not_end_tags() {
        assert_eq!(
            clean_text("<p><a title=\"a < b > c\" href='x>y'>link</a> text</p>"),
            "link text"
        );
        assert_eq!(
            clean_text(
                "<div class=\"cookie\" data-x=\"a<b\">Accept</div><p>The article body is longer than the banner.</p>"
            ),
            "The article body is longer than the banner."
        );
    }

    #[test]
    fn unclosed_markdown_fence_is_code_to_the_end() {
        let source = "Example:\n\n~~~html\n<script>example()</script>\n<b>bold</b>";

        assert_eq!(clean_text_structured(source), source);
    }

    #[test]
    fn inline_triple_backtick_span_is_not_a_fence() {
        let source = "```x``` is inline\n<div class=\"cookie-consent\">Accept</div><p>The article body that should be kept intact.</p>";

        assert_eq!(
            clean_text(source),
            "```x``` is inline The article body that should be kept intact."
        );
    }

    #[test]
    fn removed_block_end_ignores_markup_inside_quoted_attributes() {
        let source = "<div class=\"cookie\"><a title=\"x>y</div>\">COOKIE_LEAK</a></div><p>The article body is much longer than the banner text, so the guard allows removal.</p>";

        assert_eq!(
            clean_text(source),
            "The article body is much longer than the banner text, so the guard allows removal."
        );
    }

    #[test]
    fn aside_with_note_role_is_kept() {
        let source = "<p>Install the package and configure it.</p><aside role=\"note\">Rotate keys yearly.</aside>";

        assert_eq!(
            clean_text(source),
            "Install the package and configure it. Rotate keys yearly."
        );
    }

    #[test]
    fn attribute_match_never_removes_most_of_the_page() {
        let source = "<div class=\"layout has-sidebar\"><p>The whole article lives in this wrapper.</p></div>";

        assert_eq!(
            clean_text(source),
            "The whole article lives in this wrapper."
        );
    }

    #[test]
    fn attribute_match_compares_visible_text_not_markup() {
        // Scripts in <head> outweigh the article in bytes, not in visible text.
        let source = format!(
            "<html><head><script>{}</script></head><body><div class=\"Page-ad-margins\">\
             <p>The article body is the visible text of this page.</p></div>\
             <div class=\"ad\">Buy now</div></body></html>",
            "x".repeat(10_000)
        );

        assert_eq!(
            clean_text(&source),
            "The article body is the visible text of this page."
        );
    }

    #[test]
    fn attribute_match_never_removes_most_of_an_article() {
        // Site chrome outside the <article> outweighs the article body.
        let source = format!(
            "<ul>{}</ul><article><h1>Title</h1>\
             <div class=\"content-with-sidebar-wrp\"><p>Body of the story here.</p></div>\
             <div class=\"share\">Share</div></article>",
            "<li>Trending link text</li>".repeat(20)
        );

        let cleaned = clean_text(&source);

        assert!(cleaned.contains("Body of the story here."), "{cleaned}");
        assert!(!cleaned.contains("Share"), "{cleaned}");
    }

    #[test]
    fn attribute_guard_counts_text_the_way_the_cleaner_parses_it() {
        let story = "<div class=\"sidebar-wrap\"><p>The story is the main text here.</p></div>";
        let cases = [
            // `<script>` in Markdown code is text, not the start of a script.
            format!("Use `<script>` here.\n\n{story}"),
            // Whitespace references and characters are not visible text.
            format!("{story}<p>{}</p>", "&nbsp; &#160;".repeat(100)),
            format!("{story}<p>{}</p>", "\u{a0}\u{3000}".repeat(100)),
            format!(
                "{story}<p>{}</p>",
                "&hairsp;&ThickSpace;&nbsp &#xA0".repeat(100)
            ),
            format!(
                "{story}<p>{}</p>",
                "&#000000000160;&#x00000000A0;".repeat(100)
            ),
            // A quoted `>` does not end a tag.
            format!("{story}<span title=\"a > {}\"></span>", "b".repeat(200)),
            // An unclosed <nav> hides nothing; a nested one is removed whole.
            format!("<nav>Menu {story}"),
            format!(
                "{story}<nav><nav>a</nav>{}</nav>",
                "hidden menu link ".repeat(30)
            ),
        ];

        for source in cases {
            let cleaned = clean_text(&source);
            assert!(
                cleaned.contains("The story is the main text here."),
                "{source:?}"
            );
        }
    }

    #[test]
    fn attribute_guard_keeps_elements_whose_end_it_cannot_measure() {
        // The balancing </div> is inside inline code, which the cleaner keeps as text.
        let source = "<div class=\"sidebar\">The whole article explains `</div>` literally.</div>";

        assert!(clean_text(source).contains("The whole article explains"));
    }

    #[test]
    fn attribute_guard_is_linear_without_closing_brackets() {
        let source = format!("<div class=\"ad\">x</div>{}", "<".repeat(1_000_000));

        assert_fast(&source, clean_text);
    }

    #[test]
    fn structured_clean_turns_html_blocks_into_paragraphs() {
        let source = "<h1>Title</h1><p>Alpha <b>bold</b></p><script>x()</script><ul><li>one</li><li>two</li></ul>";

        assert_eq!(
            clean_text_structured(source),
            "Title\n\nAlpha bold\n\none\ntwo"
        );
    }

    #[test]
    fn drops_navigation_footer_and_inline_svg() {
        let source = "<nav><a>Home</a> <a>Login</a></nav><p>Body</p><svg><path d='M0'/></svg><footer>Copyright</footer>";

        assert_eq!(clean_text(source), "Body");
    }

    #[test]
    fn unclosed_layout_tag_keeps_following_content() {
        assert_eq!(clean_text("<nav>Menu<p>Body text</p>"), "Menu Body text");
    }

    #[test]
    fn self_closing_noise_tag_keeps_following_content() {
        assert_eq!(clean_text("<svg width='1'/><p>Body</p>"), "Body");
    }

    #[test]
    fn unclosed_script_still_hides_trailing_code() {
        assert_eq!(clean_text("<p>Body</p><script>track()"), "Body");
    }

    #[test]
    fn nested_noise_blocks_are_fully_removed() {
        let source =
            "<template>hidden<template>nested</template>still hidden</template><p>Body</p>";

        assert_eq!(clean_text(source), "Body");
        assert_eq!(
            clean_text("<svg><svg><path/></svg>inner</svg><nav><nav>a</nav>b</nav>Text"),
            "Text"
        );
    }

    #[test]
    fn script_ends_at_first_close_even_with_nested_looking_markup() {
        assert_eq!(
            clean_text("<script>var s = '<script>';</script><p>Body</p>"),
            "Body"
        );
    }

    #[test]
    fn flat_clean_is_unchanged() {
        assert_eq!(
            clean_text("<h1>Title</h1><p>Alpha</p>\n\nBeta"),
            "Title Alpha Beta"
        );
    }

    /// Runs `clean` on `unit` repeated until the input is about 1 MB. Each of these
    /// shapes made cleaning quadratic (seconds to hours); linear work stays far
    /// below the bound.
    fn assert_linear(unit: &str, clean: fn(&str) -> String) {
        assert_fast(&unit.repeat(1_000_000 / unit.len()), clean);
    }

    fn assert_fast(text: &str, clean: fn(&str) -> String) {
        let unit = &text[..text.len().min(40)];
        let started = std::time::Instant::now();
        clean(text);
        let elapsed = started.elapsed();
        assert!(elapsed.as_secs() < 10, "{unit:?} took {elapsed:?}");
    }

    #[test]
    fn unclosed_noise_blocks_are_not_rescanned() {
        assert_linear("<nav>", clean_text);
        assert_linear("<nav><nav></nav>", clean_text_structured);
        assert_linear("<div class=\"sidebar\">", clean_text);
    }

    #[test]
    fn unclosed_declarations_are_not_rescanned() {
        assert_linear("<!", clean_text);
        assert_linear("<?", clean_text);
    }

    #[test]
    fn nested_pre_tags_are_not_rescanned() {
        assert_linear("<pre>", clean_text_structured);
        assert_linear("<pre>`` &#96;", clean_text_structured);
    }

    #[test]
    fn nested_pre_fences_stay_linear_in_size() {
        // One fence per nested <pre>, each as long as the backtick run, was ~10 GB here.
        let text = "<pre>".repeat(100_000) + &"`".repeat(100_000);
        assert!(clean_text(&text).len() <= text.len());
        assert!(clean_text_structured(&text).len() <= text.len());
    }

    #[test]
    fn nested_pre_gets_one_fence_around_all_its_code() {
        assert_eq!(
            clean_text_structured("<pre>a<pre>b</pre>c</pre>d"),
            "```\na\nb\nc\n```\n\nd"
        );
    }

    #[test]
    fn unclosed_quoted_tags_are_not_rescanned() {
        // Each `<a` scans through every later quoted attribute to the end of the text.
        assert_fast(
            &format!("<nav>{}", "<a x=\"' y='".repeat(90_000)),
            clean_text,
        );
    }

    #[test]
    fn unmatched_code_spans_are_not_rescanned() {
        // Every run length is unique, so each span scans to the end looking for its close.
        let text: String = (1..4_000).map(|run| "`".repeat(run) + "a").collect();
        assert_fast(&text, clean_text);
    }

    #[test]
    fn closed_noise_block_after_many_unclosed_ones_is_removed() {
        let text = "<nav>".repeat(1_000) + "<footer>menu</footer><p>body</p>";
        assert_eq!(clean_text(&text), "body");
    }

    #[test]
    fn outer_pre_fence_covers_code_after_a_nested_pre() {
        let cleaned = clean_text_structured("<pre><pre>x</pre>\n```\n    keep_indent</pre>");
        assert_eq!(cleaned, "````\n\nx\n\n```\n    keep_indent\n````");
    }

    #[test]
    fn many_closed_noise_blocks_are_all_removed() {
        let text = "<nav>menu</nav><p>keep</p>".repeat(5_000);
        assert_eq!(clean_text(&text), vec!["keep"; 5_000].join(" "));
    }

    #[test]
    fn unconsumed_tags_in_quoted_attributes_are_not_reclassified() {
        // Every `<a` closes at the final `">` and falls back to text; classifying each
        // one's attributes reparsed the rest of the text.
        assert_fast(&("<a x=\"' y='".repeat(90_000) + "'\">"), clean_text);
    }

    #[test]
    fn comment_openers_in_code_or_scripts_do_not_hide_later_tags() {
        // The prefix of unclosed <nav> tags forces the indexed lookup path.
        for prefix in [String::new(), "<nav>".repeat(20_000)] {
            let script =
                format!("{prefix}<script>let s = \"<!--\";</script><nav>menu</nav><p>body</p>");
            assert_eq!(clean_text(&script), "body");
            let code = format!("{prefix}Use `<!--` here.<nav>menu</nav><p>body</p>");
            assert_eq!(clean_text(&code), "Use `<!--` here. body");
        }
    }
}
