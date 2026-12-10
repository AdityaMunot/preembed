# Cleaning

`Pipeline` cleans every document before chunking (`Pipeline(clean=False)` or `--no-clean` skips it). Cleaning:

- replaces a leading YAML (`---`) or TOML (`+++`) frontmatter block with its `title`, `description`, and `summary` values as plain text, dropping other keys such as `abstract` or `excerpt` (see [Frontmatter](#frontmatter));
- strips HTML tags, and drops `script`, `style`, `nav`, `footer`, `noscript`, `template`, and `svg` blocks entirely;
- drops elements whose class, id, or role mark them as cookie banners, newsletters, share or related links, or sidebars (`<aside>` unless it is a note or warning);
- keeps text that only looks like a tag (`a<b`, `List<T>`) and markdown code;
- decodes HTML entities after tags are stripped, so `&lt;div&gt;` survives as text;
- normalizes whitespace and Unicode (NFKC), keeping code indentation and paragraph boundaries.

## `clean_text`

```python
from preembed import clean_text

clean_text("<nav>Home</nav><p>Hello &amp; welcome</p><footer>(c)</footer>")
# 'Hello & welcome'

clean_text("<h1>Title</h1><p>One.</p><p>Two.</p>", preserve_structure=True)
# 'Title\n\nOne.\n\nTwo.'
```

Without `preserve_structure`, all whitespace collapses to single spaces. `Pipeline` always cleans with `preserve_structure=True` so the chunker can split on headings, paragraphs, and code fences.

## Custom cleaning rules

`register_cleaner(pattern, replacement="")` adds a regex rule that runs after the built-in cleaning, in `clean_text` and in every `Pipeline`. Patterns use [Rust regex syntax](https://docs.rs/regex/latest/regex/#syntax) and are compiled once; in `replacement`, `$1` or `${name}` insert groups and `$$` is a literal dollar. An invalid pattern raises `ValueError`.

```python
from preembed import clean_text, clear_cleaners, register_cleaner

register_cleaner(r"Page \d+ of \d+")
clean_text("Intro text. Page 3 of 9 More text.")  # 'Intro text.  More text.'
clear_cleaners()
```

Rules are process-wide: they apply to every `Pipeline` in the process, are not saved by `to_config()`, and `clear_cleaners()` removes them all.

## Frontmatter

`Pipeline(frontmatter="text")` (the default, `--frontmatter text`) replaces a leading YAML or TOML frontmatter block with its `title`, `description`, and `summary` values as plain paragraphs, so chunks keep the words that describe the page but not the metadata syntax. `frontmatter="strip"` removes the block entirely, and `frontmatter="keep"` leaves it in the text. Either way, the parsed values reach `keep` and `group` functions as [`DocumentInfo.frontmatter`](dedupe.md#versioned-sources): scalars as strings, lists as lists of strings, and anything more complex as its raw text.

CSV, TSV, and JSON files are data, so a leading `---` record in them is never treated as frontmatter.
