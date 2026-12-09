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

        let normalized = normalize_whitespace(line);
        if normalized.is_empty() {
            pending_blank = !output.is_empty();
            continue;
        }
        if !output.is_empty() {
            output.push_str(if pending_blank { "\n\n" } else { "\n" });
        }
        output.push_str(&normalized);
        pending_blank = false;
        fence = fence_open(&normalized);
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

fn strip_html_noise(text: &str, keep_blocks: bool) -> String {
    let closed = closing_tag_names(text);
    let last_gt = text.rfind('>');
    let mut output = String::with_capacity(text.len());
    let mut index = 0;
    // Fence length opened for each enclosing <pre>, longer than any backtick run inside
    // it. Only the outermost <pre> in structured mode gets a fence (0 otherwise): nested
    // fences add nothing inside a code block, and scanning and emitting one per nested
    // <pre> made time and output quadratic.
    let mut pre_fences: Vec<usize> = Vec::new();
    let mut block_budget = BLOCK_SCAN_BUDGET_FACTOR * text.len() + BLOCK_SCAN_BUDGET_MIN;

    while index < text.len() {
        let remaining = &text[index..];
        let at_line_start = index == 0 || text.as_bytes()[index - 1] == b'\n';

        // Markdown code is copied verbatim so `a<b` or `List<T>` inside it survives.
        if pre_fences.is_empty() {
            if at_line_start {
                if let Some(end) = markdown_fence_end(text, index) {
                    output.push_str(&text[index..end]);
                    index = end;
                    continue;
                }
            }
            // Only backticks need the escape check, so each backslash run is scanned
            // at most once.
            let escaped = remaining.starts_with('`')
                && text[..index]
                    .bytes()
                    .rev()
                    .take_while(|byte| *byte == b'\\')
                    .count()
                    % 2
                    == 1;
            if remaining.starts_with('`') && !escaped {
                let run = remaining.len() - remaining.trim_start_matches('`').len();
                let end = code_span_end(text, index, run).unwrap_or(index + run);
                output.push_str(&text[index..end]);
                index = end;
                continue;
            }
        }

        if remaining.starts_with('<') {
            match parse_markup(text, index, last_gt) {
                Some(Markup::Comment { end }) => {
                    output.push(' ');
                    index = end;
                    continue;
                }
                Some(Markup::Close { name, end }) => {
                    if name == "pre" && !pre_fences.is_empty() {
                        let fence = pre_fences.pop().unwrap_or_default();
                        if !keep_blocks {
                            output.push(' ');
                        } else if fence == 0 {
                            output.push('\n');
                        } else {
                            output.push('\n');
                            push_fence(&mut output, fence);
                            output.push_str("\n\n");
                        }
                    } else {
                        push_separator(&mut output, &name, keep_blocks, !pre_fences.is_empty());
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
                    if let Some(kind) = noise_kind(inner, &name, self_closing) {
                        let close = find_block_end(text, end, &name, &mut block_budget);
                        // Unclosed script/style hides everything after it; other unclosed
                        // blocks hide nothing.
                        let block_end = close
                            .or_else(|| SCRIPT_TAGS.contains(&name.as_str()).then_some(text.len()));
                        // An attribute match never removes most of the page (e.g. a
                        // `has-sidebar` wrapper around the whole article).
                        let allowed = kind == NoiseKind::Tag
                            || block_end.is_some_and(|stop| (stop - index) * 2 <= text.len());
                        if let (Some(stop), true) = (block_end, allowed) {
                            output.push_str(tag_separator(&name, keep_blocks));
                            index = stop;
                            continue;
                        }
                    }
                    if self_closing || is_structural(&name) || closed.contains(&name) {
                        if name == "pre" && !self_closing {
                            let fence = if !keep_blocks {
                                output.push(' ');
                                0
                            } else if !pre_fences.is_empty() {
                                output.push('\n');
                                0
                            } else {
                                let fence = pre_fence_len(text, end);
                                output.push_str("\n\n");
                                push_fence(&mut output, fence);
                                output.push('\n');
                                fence
                            };
                            pre_fences.push(fence);
                        } else {
                            push_separator(&mut output, &name, keep_blocks, !pre_fences.is_empty());
                        }
                        index = end;
                        continue;
                    }
                    // Not markup: comparisons such as `a<b and c>d` stay text.
                }
                None => {}
            }
        }

        let character = remaining
            .chars()
            .next()
            .expect("remaining text is not empty");
        output.push(character);
        index += character.len_utf8();
    }

    output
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
/// `last_gt` is the position of the last `>` in `text`, so a declaration with no `>`
/// after it is rejected without rescanning the rest of the text.
fn parse_markup(text: &str, index: usize, last_gt: Option<usize>) -> Option<Markup<'_>> {
    let rest = &text[index + 1..];
    if rest.starts_with("!--") {
        let end = text[index..]
            .find("-->")
            .map_or(text.len(), |offset| index + offset + 3);
        return Some(Markup::Comment { end });
    }
    if rest.starts_with('!') || rest.starts_with('?') {
        if last_gt.is_none_or(|position| position < index) {
            return None;
        }
        let end = index + text[index..].find('>')? + 1;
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
    let end = tag_end(text, name_start + name_len)? + 1;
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

/// Index of the `>` ending a tag whose attributes start at `from`. Quoted attribute
/// values may contain `<` and `>`; an unquoted `<` means this is not a tag.
fn tag_end(text: &str, from: usize) -> Option<usize> {
    let mut quote: Option<u8> = None;
    let mut after_equals = false;
    for (offset, byte) in text.as_bytes()[from..].iter().copied().enumerate() {
        match quote {
            Some(open) if byte == open => quote = None,
            Some(_) => {}
            None => match byte {
                b'>' => return Some(from + offset),
                b'<' => return None,
                b'"' | b'\'' if after_equals => quote = Some(byte),
                _ => {}
            },
        }
        if quote.is_none() && !byte.is_ascii_whitespace() {
            after_equals = byte == b'=';
        }
    }
    None
}

/// Length of the code fence for a `<pre>` whose content starts at `start`: three
/// backticks, or one more than the longest backtick run before the next `</pre`.
fn pre_fence_len(text: &str, start: usize) -> usize {
    let close = find_ascii_case_insensitive(text, start, "</pre").unwrap_or(text.len());
    // Entities are decoded after cleaning, so encoded backticks count too.
    const ENTITIES: [&str; 5] = ["&#96;", "&#096;", "&#x60;", "&#X60;", "&grave;"];
    let content = &text[start..close];
    let (mut longest, mut run, mut position) = (0, 0, 0);
    while position < content.len() {
        let rest = &content[position..];
        let width = if rest.starts_with('`') {
            1
        } else {
            ENTITIES
                .iter()
                .find(|entity| rest.starts_with(*entity))
                .map_or(0, |entity| entity.len())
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
    longest.max(2) + 1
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
fn closing_tag_names(text: &str) -> std::collections::HashSet<String> {
    let mut names = std::collections::HashSet::new();
    let mut position = 0;
    while let Some(offset) = text[position..].find("</") {
        let start = position + offset + 2;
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

/// End of an inline code span opened by a run of `run` backticks at `index`, if it closes
/// with the same run before the paragraph ends.
fn code_span_end(text: &str, index: usize, run: usize) -> Option<usize> {
    let mut position = index + run;
    loop {
        let offset = text[position..].find('`')?;
        let start = position + offset;
        if text[position..start].contains("\n\n") {
            return None;
        }
        let length = text[start..].len() - text[start..].trim_start_matches('`').len();
        if length == run {
            return Some(start + run);
        }
        position = start + length;
    }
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

/// Bytes that searches for the end of non-script noise blocks may scan, per byte of input
/// plus a floor. Each unclosed `<nav>` would otherwise rescan the rest of the text, which is
/// quadratic; once the budget is spent, remaining blocks are treated as unclosed and kept.
const BLOCK_SCAN_BUDGET_FACTOR: usize = 16;
const BLOCK_SCAN_BUDGET_MIN: usize = 1 << 20;

fn find_block_end(text: &str, start: usize, tag: &str, budget: &mut usize) -> Option<usize> {
    if SCRIPT_TAGS.contains(&tag) {
        // Raw-text elements end at the first closing tag; their content is not parsed as markup.
        let close_prefix = format!("</{}", tag);
        let close_start = find_ascii_case_insensitive(text, start, &close_prefix)?;
        let close_end_offset = text[close_start..].find('>')?;
        return Some(close_start + close_end_offset + 1);
    }

    let mut depth = 1usize;
    let mut position = start;
    loop {
        if *budget == 0 {
            return None;
        }
        let Some(open_offset) = text[position..].find('<') else {
            // The failed search scanned the rest of the text.
            *budget = budget.saturating_sub(text.len() - position);
            break None;
        };
        let tag_start = position + open_offset;
        let scanned_from = position;
        if text[tag_start..].starts_with("<!--") {
            position = text[tag_start..]
                .find("-->")
                .map_or(text.len(), |offset| tag_start + offset + 3);
            *budget = budget.saturating_sub(position - scanned_from);
            continue;
        }
        // Quoted attribute values may contain `<` and `>`; a bare `<` is not a tag.
        let Some(tag_end) = tag_end(text, tag_start + 1) else {
            position = tag_start + 1;
            *budget = budget.saturating_sub(position - scanned_from);
            continue;
        };
        *budget = budget.saturating_sub(tag_end + 1 - scanned_from);
        let inner = &text[tag_start + 1..tag_end];

        if is_closing_tag(inner, tag) {
            depth -= 1;
            if depth == 0 {
                break Some(tag_end + 1);
            }
        } else if is_opening_tag(inner, tag) && !inner.trim_end().ends_with('/') {
            depth += 1;
        }
        position = tag_end + 1;
    }
}

fn is_closing_tag(tag: &str, expected: &str) -> bool {
    let Some(rest) = tag.trim_start().strip_prefix('/') else {
        return false;
    };
    let name = rest
        .split(|character: char| character.is_whitespace() || character == '>')
        .next()
        .unwrap_or("");

    name.eq_ignore_ascii_case(expected)
}

fn is_opening_tag(tag: &str, expected: &str) -> bool {
    let trimmed = tag.trim_start();

    if trimmed.starts_with('/') || trimmed.starts_with('!') || trimmed.starts_with('?') {
        return false;
    }

    let name = trimmed
        .split(|character: char| character.is_whitespace() || character == '/' || character == '>')
        .next()
        .unwrap_or("");

    name.eq_ignore_ascii_case(expected)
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
    use super::{clean_text, clean_text_structured};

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
        let text = unit.repeat(1_000_000 / unit.len());
        let started = std::time::Instant::now();
        clean(&text);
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
    fn many_closed_noise_blocks_are_all_removed() {
        // Found blocks must not be charged the rest of the text against the scan budget.
        let text = "<nav>menu</nav><p>keep</p>".repeat(5_000);
        assert_eq!(clean_text(&text), vec!["keep"; 5_000].join(" "));
    }
}
