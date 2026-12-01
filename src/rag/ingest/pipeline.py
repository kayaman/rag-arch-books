"""Ingestion pipeline: PDFs -> library tree + chunks + BM25-ready text + graph + vectors.

    uv run rag ingest              # everything (embeddings need VOYAGE_API_KEY)
    uv run rag ingest --no-embed   # all local steps, no API calls
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rag.config import settings
from rag.ingest.chunking import chunk_book
from rag.ingest.extract import Book, extract_book
from rag.ingest.graph_build import build_graph
from rag.ingest.index_terms import IndexEntry, parse_index
from rag.ingest.library import assign_files, write_book, write_catalog


def _process(pdf: Path) -> tuple[dict, list[dict]]:
    """Per-book work (runs in a worker process)."""
    book = extract_book(pdf)
    assign_files(book)
    entries = parse_index(pdf, book)
    return book.to_dict(), [e.__dict__ for e in entries]


def run(embed: bool = True, log=lambda *a: print(*a, flush=True)) -> dict:
    t0 = time.time()
    pdfs = sorted(settings.pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {settings.pdf_dir}")
    index_dir, library_dir = settings.index_dir, settings.library_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    library_dir.mkdir(parents=True, exist_ok=True)

    # 1. extract (parallel: PyMuPDF is CPU-bound)
    log(f"[1/6] extracting text + structure from {len(pdfs)} PDFs ...")
    books: list[Book] = []
    entries: dict = {}
    with ProcessPoolExecutor() as pool:
        for book_d, ents in pool.map(_process, pdfs):
            book = Book.from_dict(book_d)
            # Two PDFs with the same title would collide; disambiguate.
            while any(b.slug == book.slug for b in books):
                book.slug += "-2"
                assign_files(book)
            books.append(book)
            entries[book.slug] = [IndexEntry(**e) for e in ents]
            log(
                f"      {book.title[:52]:52} {book.page_count:4} pp  {len(book.units):3} units "
                f"{len(book.sections):4} sections  {len(entries[book.slug]):5} index terms"
            )

    # 2. library tree
    log("[2/6] writing markdown library ...")
    for b in books:
        write_book(b, library_dir)
    write_catalog(books, library_dir)

    # 3. chunks
    log("[3/6] chunking ...")
    chunks = [c for b in books for c in chunk_book(b)]
    with open(index_dir / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict()) + "\n")
    words = np.array([c.words for c in chunks])
    log(f"      {len(chunks)} chunks; words/chunk median {int(np.median(words))}, p95 {int(np.percentile(words, 95))}")

    # 4. graph
    log("[4/6] building concept graph from back-of-book indexes ...")
    graph = build_graph(books, entries)
    (index_dir / "graph.json").write_text(json.dumps(graph))
    n_edges = sum(len(v) for v in graph["edges"].values()) // 2
    log(f"      {len(graph['concepts'])} concepts, {n_edges} edges, {len(graph['aliases'])} aliases")

    # 5. manifest (BM25 is built in memory at server start: it takes ~2s)
    log("[5/6] writing manifest ...")
    manifest = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "books": [
            {
                "slug": b.slug,
                "title": b.title,
                "file": b.file,
                "page_count": b.page_count,
                "page_offset": b.page_offset,
                "chapters": sum(1 for u in b.units if u.kind in ("chapter", "appendix")),
            }
            for b in books
        ],
        "chunks": len(chunks),
        "concepts": len(graph["concepts"]),
        "settings": {
            "chunk_target_words": settings.chunk_target_words,
            "chunk_overlap_words": settings.chunk_overlap_words,
            "voyage_model": settings.voyage_model,
            "embedding_dim": settings.embedding_dim,
        },
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # 6. embeddings
    if embed:
        log("[6/6] embedding chunks with Voyage AI ...")
        try:
            from rag.ingest.embed import embed_chunks

            vecs = embed_chunks(chunks, index_dir, log=log)
            np.save(index_dir / "embeddings.npy", vecs)
            (index_dir / "embeddings.json").write_text(
                json.dumps({"model": settings.voyage_model, "dim": settings.embedding_dim, "chunk_ids": [c.id for c in chunks]})
            )
        except RuntimeError as e:
            log(f"      skipped: {e}")
    else:
        log("[6/6] embeddings skipped (--no-embed)")

    log(f"done in {time.time() - t0:.0f}s")
    return manifest
