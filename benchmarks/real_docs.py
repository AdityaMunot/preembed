"""Real-corpus benchmark: a versioned docs folder, ingested the way RAG apps do it.

Compares what each ingestion recipe sends to the embedder and what a retriever
then returns to the agent. Default corpus is the crewAI docs (MDX, one folder per
release), pinned to a commit so results are reproducible:

    git clone --filter=blob:none --sparse https://github.com/crewAIInc/crewAI.git
    git -C crewAI sparse-checkout set docs
    git -C crewAI checkout 02b55fea7471c8f6f1efd3e9696ca29ddfab2313
    python benchmarks/real_docs.py crewAI/docs --lang en

The folder layout must be ``<version>/<lang>/<page>.mdx``. Queries are the
frontmatter ``description`` of each page in ``--latest`` (default ``edge``). The
gold answer is that page in that version (``hit_at_k``); ``hit_at_k_any_version``
also accepts the same page from an older release. Retrieval is BM25 over each
recipe's chunks, top-k.

The selected files are first copied into a staging folder (not timed). Every
recipe is then timed on reading those files and processing them; each time is
the best of ``--repeats`` runs. Competitors are optional and skipped with a note
when not installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from preembed.compare import BM25, redundant_flags

Chunks = list[tuple[str, str]]  # (relative source path, chunk text)
# A recipe, plus the recipe whose output (and time) it builds on.
Recipe = tuple[Callable[[], Chunks], str | None]

_DESCRIPTION = re.compile(r"^description:\s*[\"']?(.+?)[\"']?\s*$", re.M)


def load_docs(root: Path, lang: str) -> list[tuple[str, str]]:
    # Select with Pipeline's own traversal (hidden paths, depth limit) so every
    # recipe, including preembed, gets exactly the same files.
    from preembed.pipeline import _list_folder

    files = [
        p
        for p in _list_folder(root)[0]
        if p.suffix == ".mdx" and p.relative_to(root).parts[1:2] == (lang,)
    ]
    return [
        (
            p.relative_to(root).as_posix(),
            p.read_text(encoding="utf-8", errors="replace"),
        )
        for p in files
    ]


def read_staged(staged: Path, paths: list[str]) -> list[tuple[str, str]]:
    return [
        (path, (staged / path).read_text(encoding="utf-8", errors="replace"))
        for path in paths
    ]


def page_of(path: str) -> str:
    """Page identity without the version and language folders."""
    return path.split("/", 2)[2]


def exact_content_dedupe(chunks: Chunks) -> Chunks:
    seen: set[bytes] = set()
    kept = []
    for path, text in chunks:
        digest = hashlib.sha1(text.encode()).digest()
        if digest not in seen:
            seen.add(digest)
            kept.append((path, text))
    return kept


def build_recipes(
    staged: Path,
    paths: list[str],
    args: argparse.Namespace,
    encoding,
    notes: list[str],
) -> dict[str, Recipe]:
    """Recipes that read ``paths`` from ``staged`` and return their chunks."""
    # Every recipe treats special-token text such as "<|endoftext|>" as plain text.
    size, overlap = args.chunk_size, args.overlap
    encode = encoding.encode_ordinary
    recipes: dict[str, Recipe] = {}
    langchain_cache: Chunks = []

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        def langchain() -> Chunks:
            splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name="cl100k_base",
                chunk_size=size,
                chunk_overlap=overlap,
                disallowed_special=(),
            )
            langchain_cache[:] = [
                (path, c)
                for path, text in read_staged(staged, paths)
                for c in splitter.split_text(text)
            ]
            return langchain_cache

        recipes["LangChain recursive splitter"] = (langchain, None)
    except ImportError:
        notes.append("langchain-text-splitters not installed: LangChain rows skipped.")

    try:
        from llama_index.core import Document
        from llama_index.core.node_parser import SentenceSplitter

        def llamaindex() -> Chunks:
            splitter = SentenceSplitter(
                chunk_size=size, chunk_overlap=overlap, tokenizer=encode
            )
            nodes = splitter.get_nodes_from_documents(
                [
                    Document(text=text, metadata={"path": p})
                    for p, text in read_staged(staged, paths)
                ]
            )
            return [(n.metadata["path"], n.get_content()) for n in nodes]

        recipes["LlamaIndex SentenceSplitter"] = (llamaindex, None)
    except ImportError:
        notes.append("llama-index-core not installed: LlamaIndex row skipped.")

    try:
        import chonkie as chonkie_module
        from run_benchmarks import _ordinary_chonkie_tokenizer

        def chonkie() -> Chunks:
            chunker = chonkie_module.TokenChunker(
                tokenizer=_ordinary_chonkie_tokenizer(chonkie_module, encoding),
                chunk_size=size,
                chunk_overlap=overlap,
            )
            return [
                (p, c.text)
                for p, text in read_staged(staged, paths)
                for c in chunker.chunk(text)
            ]

        recipes["chonkie TokenChunker"] = (chonkie, None)
    except ImportError:
        notes.append("chonkie not installed: chonkie row skipped.")

    if "LangChain recursive splitter" in recipes:
        recipes["LangChain + exact content-hash dedupe"] = (
            lambda: exact_content_dedupe(langchain_cache),
            "LangChain recursive splitter",
        )
        try:
            import datasketch
            from run_benchmarks import minhash_keep

            def minhash(verify: bool) -> Chunks:
                keep = minhash_keep(
                    datasketch,
                    [text for _, text in langchain_cache],
                    0.9,
                    verify=verify,
                )
                return [langchain_cache[i] for i in keep]

            recipes["LangChain + datasketch MinHashLSH (0.9)"] = (
                lambda: minhash(False),
                "LangChain recursive splitter",
            )
            recipes["LangChain + MinHashLSH + exact Jaccard check (0.9)"] = (
                lambda: minhash(True),
                "LangChain recursive splitter",
            )
        except ImportError:
            notes.append("datasketch not installed: MinHash rows skipped.")

    def preembed(**options: Any) -> Chunks:
        from preembed import Pipeline

        pipeline = Pipeline(
            chunk_size=size, overlap=overlap, tokenizer=encode, **options
        )
        result = pipeline.run(str(staged))
        return [
            (meta.source_document, text)
            for meta, text in zip(result.chunk_metadata, result.chunks, strict=True)
        ]

    def release(doc: Any) -> tuple[int, ...]:
        """Sort key for a version folder: the --latest folder first, then by number."""
        folder = doc.name.split("/", 1)[0]
        if folder == args.latest:
            return (1,)
        return (0, *(int(n) for n in re.findall(r"\d+", folder)))

    recipes["preembed Pipeline"] = (preembed, None)
    recipes["preembed Pipeline, latest version per page (keep + group)"] = (
        lambda: preembed(keep=release, group=lambda doc: page_of(doc.name)),
        None,
    )
    return recipes


def retrieval_metrics(
    chunks: Chunks, queries: list[tuple[str, str]], k: int
) -> dict[str, float]:
    """BM25 metrics; each query's gold is a ``<version>/<lang>/<page>`` path."""
    index = BM25([text for _, text in chunks])
    hits = any_version_hits = redundant = distinct = returned = 0
    for query, gold in queries:
        top = index.top(query, k)
        returned += len(top)
        paths = [chunks[i][0] for i in top]
        pages = [page_of(path) for path in paths]
        hits += gold in paths
        any_version_hits += page_of(gold) in pages
        distinct += len(set(pages))
        redundant += sum(redundant_flags([chunks[i][1] for i in top]))
    n = max(1, len(queries))
    return {
        "hit_at_k": hits / n,
        "hit_at_k_any_version": any_version_hits / n,
        "redundant_share_top_k": redundant / max(1, returned),
        "distinct_pages_top_k": distinct / n,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="docs folder: <version>/<lang>/...")
    parser.add_argument("--lang", default="en")
    parser.add_argument("--latest", default="edge", help="version folder for queries")
    parser.add_argument("--chunk-size", type=int, default=512, help="tokens")
    parser.add_argument("--overlap", type=int, default=64, help="tokens")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--repeats", type=int, default=3, help="timed runs per recipe (best is kept)"
    )
    parser.add_argument("--out", type=Path, help="also write results as JSON")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    try:
        import tiktoken
    except ImportError:
        print("tiktoken is required: pip install tiktoken", file=sys.stderr)
        return 2
    encoding = tiktoken.get_encoding("cl100k_base")
    encode = encoding.encode_ordinary

    docs = load_docs(args.root, args.lang)
    if not docs:
        print(f"no {args.lang} .mdx files under {args.root}", file=sys.stderr)
        return 2
    queries = []
    for path, text in docs:
        if path.startswith(f"{args.latest}/{args.lang}/"):
            match = _DESCRIPTION.search(text)
            if match and len(match.group(1).split()) >= 4:
                queries.append((match.group(1), path))
    if not queries:
        print(
            f"no queries: no {args.latest}/{args.lang} page has a frontmatter "
            "description of at least 4 words (see --latest)",
            file=sys.stderr,
        )
        return 2

    notes: list[str] = []
    rows = []
    seconds_by_recipe: dict[str, float] = {}
    paths = [path for path, _ in docs]
    with tempfile.TemporaryDirectory() as tmp:
        # Stage exactly the selected files (untimed): preembed reads a folder, and
        # every recipe then reads the same copies inside its timer.
        staged = Path(tmp)
        for path in paths:
            dst = staged / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.root / path, dst)
        recipes = build_recipes(staged, paths, args, encoding, notes)
        for name, (recipe, base) in recipes.items():
            runs = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                chunks = recipe()
                runs.append(time.perf_counter() - start)
            # Dedupe rows reuse the splitter output, so charge them its time too.
            seconds = min(runs) + (seconds_by_recipe.get(base, 0.0) if base else 0.0)
            seconds_by_recipe[name] = seconds
            rows.append(
                {
                    "recipe": name,
                    "seconds": seconds,
                    "chunks": len(chunks),
                    "tokens": sum(len(encode(text)) for _, text in chunks),
                    **retrieval_metrics(chunks, queries, args.top_k),
                }
            )

    versions = len({p.split("/", 1)[0] for p, _ in docs})
    megabytes = sum(len(t.encode()) for _, t in docs) / 1e6
    k = args.top_k
    print(
        f"{len(docs)} {args.lang} files, {versions} versions, {megabytes:.1f} MB; "
        f"{len(queries)} queries; {args.chunk_size} tokens, overlap {args.overlap}; "
        f"seconds = best of {args.repeats}\n"
    )
    print(
        f"| recipe | seconds | chunks | tokens to embed | hit@{k} (version-aware) "
        f"| hit@{k} (any version) | redundant in top-{k} "
        f"| distinct pages in top-{k} |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['recipe']} | {r['seconds']:.1f} | {r['chunks']:,} "
            f"| {r['tokens'] / 1e6:.2f}M | {r['hit_at_k']:.0%} "
            f"| {r['hit_at_k_any_version']:.0%} "
            f"| {r['redundant_share_top_k']:.0%} | {r['distinct_pages_top_k']:.1f} |"
        )
    for note in notes:
        print(f"\nnote: {note}")
    if args.out:
        args.out.write_text(
            json.dumps(
                {"queries": len(queries), "repeats": args.repeats, "rows": rows},
                indent=1,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
