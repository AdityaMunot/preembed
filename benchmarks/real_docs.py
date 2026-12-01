"""Real-corpus benchmark: a versioned docs folder, ingested the way RAG apps do it.

Compares what each ingestion recipe sends to the embedder and what a retriever
then returns to the agent. Default corpus is the crewAI docs (MDX, one folder per
release), pinned to a commit so results are reproducible:

    git clone --filter=blob:none --sparse https://github.com/crewAIInc/crewAI.git
    git -C crewAI sparse-checkout set docs
    git -C crewAI checkout 02b55fea7471c8f6f1efd3e9696ca29ddfab2313
    python benchmarks/real_docs.py crewAI/docs --lang en

The folder layout must be ``<version>/<lang>/<page>.mdx``. Queries are the
frontmatter ``description`` of each page in ``--latest`` (default ``edge``); the
gold answer is that page. Retrieval is BM25 over each recipe's chunks, top-k.
Competitors are optional and skipped with a note when not installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

Chunks = list[tuple[str, str]]  # (relative source path, chunk text)
# A recipe, plus the recipe whose output (and time) it builds on.
Recipe = tuple[Callable[[], Chunks], str | None]

_WORD = re.compile(r"\w+")
_DESCRIPTION = re.compile(r"^description:\s*[\"']?(.+?)[\"']?\s*$", re.M)
_REDUNDANT_JACCARD = 0.8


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


def page_of(path: str) -> str:
    """Page identity without the version and language folders."""
    return path.split("/", 2)[2]


def shingles(text: str, n: int = 5) -> set[str]:
    words = text.lower().split()
    return {" ".join(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}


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
    docs: list[tuple[str, str]], args: argparse.Namespace, encoding, notes: list[str]
) -> dict[str, Recipe]:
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
                (path, c) for path, text in docs for c in splitter.split_text(text)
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
                [Document(text=text, metadata={"path": p}) for p, text in docs]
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
            return [(p, c.text) for p, text in docs for c in chunker.chunk(text)]

        recipes["chonkie TokenChunker"] = (chonkie, None)
    except ImportError:
        notes.append("chonkie not installed: chonkie row skipped.")

    if "LangChain recursive splitter" in recipes:
        recipes["LangChain + exact content-hash dedupe"] = (
            lambda: exact_content_dedupe(langchain_cache),
            "LangChain recursive splitter",
        )
        try:
            from datasketch import MinHash, MinHashLSH

            def minhash() -> Chunks:
                lsh = MinHashLSH(threshold=0.9, num_perm=128)
                kept = []
                for i, (path, text) in enumerate(langchain_cache):
                    sig = MinHash(num_perm=128)
                    sig.update_batch([s.encode() for s in shingles(text)])
                    if not lsh.query(sig):
                        lsh.insert(str(i), sig)
                        kept.append((path, text))
                return kept

            recipes["LangChain + datasketch MinHashLSH (0.9)"] = (
                minhash,
                "LangChain recursive splitter",
            )
        except ImportError:
            notes.append("datasketch not installed: MinHash row skipped.")

    def preembed(**options: Any) -> Chunks:
        from preembed import Pipeline

        # Pipeline reads a folder, so give it exactly the selected files.
        with tempfile.TemporaryDirectory() as tmp:
            for path, _ in docs:
                dst = Path(tmp, path)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(args.root / path, dst)
            pipeline = Pipeline(
                chunk_size=size, overlap=overlap, tokenizer=encode, **options
            )
            result = pipeline.run(tmp)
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


class BM25:
    def __init__(self, chunks: Chunks, k1: float = 1.5, b: float = 0.75) -> None:
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, (_, text) in enumerate(chunks):
            counts = Counter(_WORD.findall(text.lower()))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        self.lengths = lengths
        self.avg = sum(lengths) / len(lengths) if lengths else 1.0
        self.n, self.k1, self.b = len(chunks), k1, b

    def top(self, query: str, k: int) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(_WORD.findall(query.lower())):
            postings = self.postings.get(term, [])
            idf = math.log(1 + (self.n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                norm = 1 - self.b + self.b * self.lengths[i] / self.avg
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return sorted(scores, key=lambda i: (-scores[i], i))[:k]


def retrieval_metrics(
    chunks: Chunks, queries: list[tuple[str, str]], k: int
) -> dict[str, float]:
    index = BM25(chunks)
    hits = redundant = distinct = returned = 0
    for query, gold in queries:
        top = index.top(query, k)
        returned += len(top)
        pages = [page_of(chunks[i][0]) for i in top]
        hits += gold in pages
        distinct += len(set(pages))
        seen: list[set[str]] = []
        for i in top:
            sh = shingles(chunks[i][1])
            redundant += any(
                len(sh & other) / len(sh | other) >= _REDUNDANT_JACCARD
                for other in seen
            )
            seen.append(sh)
    n = max(1, len(queries))
    return {
        "hit_at_k": hits / n,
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
    parser.add_argument("--out", type=Path, help="also write results as JSON")
    args = parser.parse_args(argv)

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
                queries.append((match.group(1), page_of(path)))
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
    for name, (recipe, base) in build_recipes(docs, args, encoding, notes).items():
        start = time.perf_counter()
        chunks = recipe()
        seconds = time.perf_counter() - start
        # Dedupe rows reuse the splitter output, so charge them the split time too.
        seconds += seconds_by_recipe.get(base, 0.0) if base else 0.0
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
        f"{len(queries)} queries; {args.chunk_size} tokens, overlap {args.overlap}\n"
    )
    print(
        f"| recipe | seconds | chunks | tokens to embed | hit@{k} "
        f"| redundant in top-{k} | distinct pages in top-{k} |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['recipe']} | {r['seconds']:.1f} | {r['chunks']:,} "
            f"| {r['tokens'] / 1e6:.2f}M | {r['hit_at_k']:.0%} "
            f"| {r['redundant_share_top_k']:.0%} | {r['distinct_pages_top_k']:.1f} |"
        )
    for note in notes:
        print(f"\nnote: {note}")
    if args.out:
        args.out.write_text(
            json.dumps({"queries": len(queries), "rows": rows}, indent=1)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
