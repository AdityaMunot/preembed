"""Deterministic synthetic corpus for preembed benchmarks.

Generates a mix of markdown docs, HTML pages wrapped in boilerplate, noisy logs,
and injected duplicates (exact, reformatted, near). Ground truth is returned with
the documents so quality metrics can be computed without manual labelling.

Usage:
    python benchmarks/corpus.py --docs 2000 --out benchmarks/.corpus/demo
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_SEED = 1337
DEFAULT_DUPLICATE_RATE = 0.15
MANIFEST_NAME = ".manifest.json"
SUPPORTED_SUFFIXES = frozenset(
    {
        "",
        ".txt",
        ".text",
        ".md",
        ".markdown",
        ".mdx",
        ".rst",
        ".adoc",
        ".asciidoc",
        ".org",
        ".tex",
        ".html",
        ".htm",
        ".xhtml",
        ".log",
        ".json",
        ".csv",
        ".tsv",
    }
)

# Unique tokens planted inside boilerplate regions; any output chunk containing
# one of them is leaked boilerplate.
BOILERPLATE_MARKERS = {
    "nav": "bpnav7f3a",
    "footer": "bpfooter7f3a",
    "script": "bpscript7f3a",
    "style": "bpstyle7f3a",
    "cookie_banner": "bpcookie7f3a",
}

_WORDS = (
    "the a an of to in for on with by from as at into about over under between "
    "data model index vector query cache request response server client token "
    "embedding chunk document pipeline retrieval search latency throughput memory "
    "cluster node shard replica schema table column record batch stream queue "
    "event handler worker thread process config option parameter default value "
    "error warning timeout retry backoff limit quota budget cost price invoice "
    "customer account user session login password permission role policy audit "
    "report metric dashboard alert incident outage deploy release version build "
    "test coverage benchmark profile trace span log level debug info critical "
    "network packet socket port host domain certificate key secret vault storage "
    "bucket object file folder path archive backup restore snapshot migration "
    "upgrade rollback feature flag experiment cohort segment funnel conversion "
    "growth revenue margin forecast quarter annual monthly weekly daily hourly "
    "fast slow stable flaky robust simple complex large small new old primary "
    "secondary internal external public private shared local remote global "
    "improves reduces increases handles supports enables prevents requires "
    "returns accepts stores loads parses writes reads sends receives validates "
    "configures monitors scales routes filters ranks scores merges splits "
    "carefully quickly rarely often always never usually typically eventually "
    "team engineer manager analyst operator owner reviewer maintainer contributor"
).split()
_WORD_SET = frozenset(_WORDS)

_HEADINGS = (
    "Overview",
    "Getting Started",
    "Installation",
    "Configuration",
    "Architecture",
    "Usage",
    "Troubleshooting",
    "Performance",
    "Security",
    "FAQ",
    "Migration Guide",
    "Release Notes",
)

_LOG_LEVELS = ("DEBUG", "INFO", "INFO", "INFO", "WARN", "ERROR")
_SERVICES = ("api", "worker", "scheduler", "ingest", "billing", "auth")


@dataclass(slots=True)
class Document:
    name: str
    text: str
    kind: str
    duplicate_of: str | None = None
    duplicate_kind: str | None = None


def generate_corpus(
    num_docs: int,
    *,
    seed: int = DEFAULT_SEED,
    duplicate_rate: float = DEFAULT_DUPLICATE_RATE,
) -> list[Document]:
    """Return ``num_docs`` documents; ``duplicate_rate`` of them are injected copies."""
    if num_docs <= 0:
        raise ValueError("num_docs must be greater than 0")
    if not 0 <= duplicate_rate < 1:
        raise ValueError("duplicate_rate must be in [0, 1)")

    rng = random.Random(seed)
    num_originals = max(1, num_docs - int(num_docs * duplicate_rate))
    num_duplicates = num_docs - num_originals

    originals: list[Document] = []
    for index in range(num_originals):
        roll = rng.random()
        if roll < 0.4:
            name, text, kind = f"doc_{index:05d}.md", _markdown_doc(rng), "markdown"
        elif roll < 0.8:
            name, text, kind = f"doc_{index:05d}.html", _html_doc(rng), "html"
        else:
            name, text, kind = f"doc_{index:05d}.log", _log_doc(rng), "log"
        originals.append(Document(name, text, kind))

    duplicate_kinds = ("exact", "reformatted", "near")
    duplicates: list[Document] = []
    for index in range(num_duplicates):
        source = rng.choice(originals)
        duplicate_kind = duplicate_kinds[index % len(duplicate_kinds)]
        if duplicate_kind == "exact":
            text = source.text
        elif duplicate_kind == "reformatted":
            text = _reformat(source.text)
        else:
            text = _perturb_words(rng, source.text)
        duplicates.append(
            Document(
                name=f"dup_{index:05d}{Path(source.name).suffix}",
                text=text,
                kind=source.kind,
                duplicate_of=source.name,
                duplicate_kind=duplicate_kind,
            )
        )

    return originals + duplicates


def write_corpus(documents: list[Document], directory: Path) -> Path:
    """Write documents plus a hidden ground-truth manifest into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    for document in documents:
        # newline="" keeps CRLF in reformatted duplicates byte-for-byte.
        with open(directory / document.name, "w", encoding="utf-8", newline="") as f:
            f.write(document.text)
    manifest = [
        {key: value for key, value in asdict(document).items() if key != "text"}
        for document in documents
    ]
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1))
    return directory


def load_folder(path: Path) -> list[Document]:
    """Load supported text files from a user file or folder (no ground truth)."""
    if path.is_file():
        root, files = path.parent, [path]
    else:
        root = path
        files = sorted(
            file
            for file in path.rglob("*")
            if file.is_file()
            and file.suffix.lower() in SUPPORTED_SUFFIXES
            and not any(part.startswith(".") for part in file.relative_to(path).parts)
        )
    return [
        Document(
            name=file.relative_to(root).as_posix(),
            text=file.read_text(encoding="utf-8", errors="replace"),
            kind=file.suffix.lower().lstrip(".") or "text",
        )
        for file in files
    ]


def _sentence(rng: random.Random, low: int = 8, high: int = 22) -> str:
    words = rng.choices(_WORDS, k=rng.randint(low, high))
    words[0] = words[0].capitalize()
    return " ".join(words) + rng.choice((".", ".", ".", "?", "!"))


def _paragraph(rng: random.Random, low: int = 3, high: int = 7) -> str:
    return " ".join(_sentence(rng) for _ in range(rng.randint(low, high)))


def _code_block(rng: random.Random) -> str:
    name = rng.choice(_WORDS)
    method = rng.choice(_WORDS)
    message = _sentence(rng, 3, 6)
    return "\n".join(
        [
            "```python",
            f"def {name}_handler(request, *, retries={rng.randint(1, 5)}):",
            f"    result = client.{method}(request, timeout={rng.randint(1, 30)})",
            "    if result.status != 200:",
            f'        raise RuntimeError("{message}")',
            "    return result.json()",
            "```",
        ]
    )


def _markdown_doc(rng: random.Random) -> str:
    parts = [f"# {rng.choice(_HEADINGS)}: {' '.join(rng.choices(_WORDS, k=3))}"]
    for _ in range(rng.randint(3, 8)):
        parts.append(f"## {rng.choice(_HEADINGS)}")
        for _ in range(rng.randint(1, 3)):
            parts.append(_paragraph(rng))
        roll = rng.random()
        if roll < 0.35:
            parts.append(_code_block(rng))
        elif roll < 0.6:
            items = [f"- {_sentence(rng, 4, 10)}" for _ in range(rng.randint(3, 6))]
            parts.append("\n".join(items))
    return "\n\n".join(parts) + "\n"


def _html_doc(rng: random.Random) -> str:
    nav = BOILERPLATE_MARKERS["nav"]
    footer = BOILERPLATE_MARKERS["footer"]
    script = BOILERPLATE_MARKERS["script"]
    style = BOILERPLATE_MARKERS["style"]
    cookie = BOILERPLATE_MARKERS["cookie_banner"]
    title = " ".join(rng.choices(_WORDS, k=4)).title()
    body = []
    for _ in range(rng.randint(3, 7)):
        body.append(f"<h2>{rng.choice(_HEADINGS)}</h2>")
        for _ in range(rng.randint(1, 3)):
            body.append(f"<p>{_paragraph(rng)}</p>")
        if rng.random() < 0.3:
            items = "".join(
                f"<li>{_sentence(rng, 4, 10)}</li>" for _ in range(rng.randint(2, 5))
            )
            body.append(f"<ul>{items}</ul>")
    main = "\n".join(body)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>.{style} {{ color: #333; margin: 0 auto; }} body {{ font-family: sans-serif; }}</style>
<script>window.dataLayer = window.dataLayer || []; gtag('config', '{script}');</script>
</head>
<body>
<nav class="top-nav"><a href="/">Home</a> <a href="/products">Products</a> <a href="/pricing">Pricing</a> <a href="/docs">Docs</a> <a href="/login">Sign in</a> <span>{nav}</span></nav>
<div class="cookie-banner">We use cookies to improve your experience. Accept all cookies {cookie}</div>
<main>
<h1>{title}</h1>
{main}
</main>
<footer><p>&copy; 2024 Example Corp. All rights reserved. <a href="/privacy">Privacy</a> <a href="/terms">Terms</a> {footer}</p></footer>
<script src="/static/app.js"></script>
<script>trackPageView('{script}');</script>
</body>
</html>
"""


def _log_doc(rng: random.Random) -> str:
    lines = []
    second = rng.randint(0, 80000)
    for _ in range(rng.randint(80, 300)):
        second += rng.randint(0, 5)
        stamp = (
            f"2024-03-{1 + second // 86400:02d}T{(second // 3600) % 24:02d}:"
            f"{(second // 60) % 60:02d}:{second % 60:02d}Z"
        )
        level = rng.choice(_LOG_LEVELS)
        service = rng.choice(_SERVICES)
        if rng.random() < 0.15:
            message = "healthcheck ok status=200 latency_ms=1"
        else:
            message = (
                f"{_sentence(rng, 4, 12)} request_id={rng.getrandbits(48):012x} "
                f"latency_ms={rng.randint(1, 2500)}"
            )
        lines.append(f"{stamp} {level:<5} [{service}] {message}")
        if level == "ERROR" and rng.random() < 0.5:
            lines.append("Traceback (most recent call last):")
            lines.append(f'  File "/srv/app/{service}.py", line {rng.randint(10, 900)}')
            lines.append(f"RuntimeError: {_sentence(rng, 3, 8)}")
    return "\n".join(lines) + "\n"


def _reformat(text: str) -> str:
    # Simulates a re-export: CRLF line endings and trailing whitespace.
    return "\r\n".join(line + "  " for line in text.split("\n"))


def _perturb_words(rng: random.Random, text: str) -> str:
    # Substitute ~1% of vocabulary words in place so chunk boundaries stay aligned.
    tokens = text.split(" ")
    for index, token in enumerate(tokens):
        if token in _WORD_SET and rng.random() < 0.01:
            tokens[index] = rng.choice(_WORDS)
    return " ".join(tokens)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the deterministic preembed benchmark corpus."
    )
    parser.add_argument("--docs", type=int, default=200, help="number of documents")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--duplicate-rate",
        type=float,
        default=DEFAULT_DUPLICATE_RATE,
        help="fraction of documents that are injected duplicates",
    )
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args(argv)

    documents = generate_corpus(
        args.docs, seed=args.seed, duplicate_rate=args.duplicate_rate
    )
    write_corpus(documents, args.out)
    total_bytes = sum(len(document.text.encode()) for document in documents)
    print(
        f"wrote {len(documents)} documents ({total_bytes / 1e6:.2f} MB) to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
