"""Parse each book's back-of-book index into structured entries.

A professional index is a hand-curated concept map: terms, sub-terms,
cross-references ("see also") and the pages that discuss them. It's the
cheapest high-quality source of graph nodes we could ask for, with no LLM
extraction pass needed.

Layout we rely on (typical O'Reilly): two columns; a sub-entry is indented one
step (~12pt) under its parent; wrapped lines continue with deeper indentation
or start with page numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from rag.ingest.extract import Book

_REFS_TAIL = re.compile(
    r"[,\s]\s*((?:[ivxlc]+|\d+)(?:\s*[-–]\s*\d+)?n?(?:\s*,\s*(?:[ivxlc]+|\d+)(?:\s*[-–]\s*\d+)?n?)*)\s*$",
    re.I,
)
_ONLY_REFS = re.compile(r"^[\d,\s–-]+$")
_SEE = re.compile(r"\((see(?: also)?)\s+([^)]*)\)?", re.I)
_LETTER_HEADER = re.compile(r"^([A-Z]|Symbols|Numbers|Numerics?)$")
# Running heads/footers on index pages: "Index | 539", "540 | Index", "8 | Book Title"
_RUNNING_HEAD = re.compile(r"^\s*\d+\s*\|\s*\S|\S\s*\|\s*\d+\s*$")


@dataclass
class IndexEntry:
    term: str
    parents: list[str]  # ancestor terms, outermost first
    pages: list[int] = field(default_factory=list)  # PDF pages
    see: list[str] = field(default_factory=list)
    see_also: list[str] = field(default_factory=list)


def _parse_refs(refs: str, offset: int) -> list[int]:
    pages: list[int] = []
    for part in refs.split(","):
        part = part.strip().rstrip("n")
        if not part or not part[0].isdigit():
            continue  # roman-numeral front matter refs are dropped
        a, _, b = part.replace("–", "-").partition("-")
        try:
            start, end = int(a), int(b) if b else int(a)
        except ValueError:
            continue
        if end < start:  # "304-07" style abbreviations
            end = int(str(start)[: len(str(start)) - len(str(end))] + str(end))
        pages.extend(p + offset for p in range(start, min(end, start + 30) + 1))
    return pages


def _lines(page: pymupdf.Page) -> list[tuple[float, float, str]]:
    """(column, x0, text) for every text line, in reading order."""
    mid = page.rect.width / 2
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                x0 = line["bbox"][0]
                out.append((0 if x0 < mid else 1, x0, text))
    return out


def parse_index(pdf_path: Path, book: Book) -> list[IndexEntry]:
    if book.index_page is None or book.page_offset is None:
        return []
    doc = pymupdf.open(pdf_path)
    entries: list[IndexEntry] = []
    # Sub-entries can continue across columns and pages, so the parent stack
    # and any half-finished wrapped line live outside the page loop.
    stack: list[IndexEntry] = []
    pending, pending_level = "", 0

    for pno in range(book.index_page, doc.page_count + 1):
        lines = _lines(doc[pno - 1])
        if any(t.lower().startswith(("about the author", "colophon")) for _, _, t in lines[:3]):
            break
        for col in (0, 1):
            col_lines = [(x, t) for c, x, t in lines if c == col and len(t) > 1 and not _LETTER_HEADER.match(t)]
            if not col_lines:
                continue
            base = min(x for x, _ in col_lines)
            xs = sorted({round(x - base) for x, _ in col_lines if round(x - base) > 2})
            step = xs[0] if xs else 12
            for x, text in col_lines:
                level = max(0, round((x - base) / step))
                if text.lower() == "index" or _LETTER_HEADER.match(text) or _RUNNING_HEAD.search(text):
                    continue
                if pending or (stack and _ONLY_REFS.match(text)):
                    joiner = "" if pending.endswith("\x00") else " "
                    text = (pending.rstrip("\x00") + joiner + text).strip() if pending else f"{stack[-1].term}, {text}"
                    if not pending and stack:
                        stack[-1].pages.extend(_parse_refs(text.split(",", 1)[1], book.page_offset))
                        continue
                    level = pending_level
                    pending = ""
                if text.endswith((",", "-", "‐", "(")) or (text.count("(") > text.count(")")):
                    # "\x00" marks a word split by a line-break hyphen: rejoin without a space.
                    pending = text.rstrip("‐-") + "\x00" if text.endswith(("‐", "-")) else text
                    pending_level = level
                    continue

                see, see_also = [], []
                for kind, target in _SEE.findall(text):
                    targets = [t.strip() for t in re.split(r";", target) if t.strip()]
                    (see_also if "also" in kind.lower() else see).extend(targets)
                text = _SEE.sub("", text).strip().rstrip(",").strip()
                pages: list[int] = []
                m = _REFS_TAIL.search(text)
                if m:
                    pages = _parse_refs(m.group(1), book.page_offset)
                    text = text[: m.start()].strip().rstrip(",").strip()
                if not text:
                    continue

                stack = stack[:level]
                entry = IndexEntry(term=text, parents=[e.term for e in stack], pages=pages, see=see, see_also=see_also)
                entries.append(entry)
                stack.append(entry)
    # Clamp to the book's real page range.
    for e in entries:
        e.pages = sorted({p for p in e.pages if 1 <= p < (book.index_page or book.page_count)})
    return entries
