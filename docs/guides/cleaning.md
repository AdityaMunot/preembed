---
description: How preembed strips HTML boilerplate, reduces frontmatter, and normalizes text, and how to add custom cleaning rules.
---

# Cleaning

`Pipeline` cleans every document before chunking (`Pipeline(clean=False)` or `--no-clean` skips it). Cleaning:

- replaces a leading YAML (`---`) or TOML (`+++`) frontmatter block with its `title`, `description`, and `summary` values as plain text, dropping other keys such as `abstract` or `excerpt` (see [Frontmatter](#frontmatter));
- strips HTML tags, and drops `script`, `style`, `nav`, `footer`, `noscript`, `template`, and `svg` blocks entirely;
- drops elements whose class, id, `aria-label`, or role mark them as page chrome such as cookie banners, newsletters, share or related links, ads, or sidebars, and `<aside>` elements unless they are notes or warnings (see [Boilerplate elements](#boilerplate-elements));
- keeps text that only looks like a tag (`a<b`, `List<T>`) and markdown code;
- decodes HTML entities after tags are stripped, so `&lt;div&gt;` survives as text;
- normalizes whitespace and Unicode (NFKC, applied after tags are removed, so full-width `＜` and `＞` stay text; the three characters NFKC would turn into a backtick or tilde, such as full-width `｀` and `～`, are left as they are so they cannot open or close a code fence), keeping code indentation and paragraph boundaries.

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
clean_text("Intro text. Page 3 of 9 More text.")  # 'Intro text. More text.'
clear_cleaners()
```

Rules run after the built-in cleaning. When a rule changes the text, whitespace is normalized again the same way, so removing text does not leave doubled or trailing spaces, and paragraph breaks are kept with `preserve_structure=True`.

Rules are process-wide: they apply to every `Pipeline` in the process, are not saved by `to_config()`, and `clear_cleaners()` removes them all.

## Boilerplate elements

An HTML element is dropped as boilerplate when its `class`, `id`, or `aria-label`, split into words at any character other than an ASCII letter or digit (so `cookie-banner` gives `cookie` and `banner`), contains one of these tokens:

`cookie`, `cookies`, `consent`, `gdpr`, `newsletter`, `subscribe`, `related`, `share`, `sharing`, `social`, `advert`, `advertisement`, `ad`, `ads`, `sponsor`, `sponsored`, `promo`, `popup`, `modal`, `breadcrumb`, `breadcrumbs`, `sidebar`, `toc`

or when its `role` is `navigation`, `banner`, `contentinfo`, `search`, `dialog`, or `alertdialog`. Attribute values are compared in lowercase. An `<aside>` is dropped unless one of these tokens marks it as a callout: `note`, `notice`, `tip`, `tips`, `hint`, `info`, `important`, `warning`, `caution`, `danger`, `alert`, `callout`, `admonition`, `example`. `<html>`, `<body>`, `<main>`, and `<article>` are never dropped for their attributes.

An element matched only by its attributes is dropped only when it holds at most half of the page's visible text, and at most half of the visible text of the `<article>` or `<main>` element it is in. Visible text is what the cleaner itself would output with attribute matches kept: non-whitespace characters, with `&amp;` counted as one character and `&nbsp;` as none. Tags, comments, and always-dropped blocks such as `<script>` do not count, so a large `<head>` full of scripts does not matter. A layout wrapper whose class happens to contain a token, such as `<div class="Page-ad-margins">` or `<div class="content-with-sidebar-wrp">` around the whole article, or a banner on an otherwise almost empty page, is kept:

```python
from preembed import clean_text

clean_text('<div class="cookie-banner">Accept cookies</div><p>The Team plan costs 12 dollars per user per month.</p>')
# 'The Team plan costs 12 dollars per user per month.'

clean_text('<div class="cookie-banner">Accept cookies</div><p>Short.</p>')
# 'Accept cookies Short.'
```

`script`, `style`, `nav`, `footer`, `noscript`, `template`, and `svg` blocks are always dropped, whatever their size.

## Frontmatter

`Pipeline(frontmatter="text")` (the default, `--frontmatter text`) replaces a leading YAML or TOML frontmatter block with its `title`, `description`, and `summary` values as plain paragraphs, so chunks keep the words that describe the page but not the metadata syntax. `frontmatter="strip"` removes the block entirely, and `frontmatter="keep"` leaves it in the text. Either way, the parsed values reach `keep` and `group` functions as [`DocumentInfo.frontmatter`](dedupe.md#versioned-sources): scalars as strings, lists as lists of strings, and anything more complex as its raw text.

CSV, TSV, and JSON files are data, so a leading `---` record in them is never treated as frontmatter.
