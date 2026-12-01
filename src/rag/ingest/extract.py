"""Step 1 of ingestion: PDF -> structured book.

For each PDF we recover three things:

* clean paragraphs (PyMuPDF text blocks, de-hyphenated, running headers and
  footers removed), each tagged with its PDF page;
* the book's *structure* from the PDF outline (bookmarks): parts, chapters
  and nested sections, and which section every paragraph belongs to;
* the offset between printed page numbers and PDF page numbers, so the
  back-of-book index (which cites printed pages) can be mapped onto the PDF.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

from rag.text import clean_block, norm_key, slugify

SKIP_TITLES = re.compile(
    r"^(cover|title page|copyright|table of contents|contents|index|colophon|dedication|"
    r"about the authors?|praise for|also by|other books)\b",
    re.I,
)
CHAPTER_RE = re.compile(r"^(chapter|appendix)\s+([0-9]+|[A-Z])\b", re.I)
PART_RE = re.compile(r"^part\s+([0-9]+|[IVXLC]+)\b", re.I)


@dataclass
class Section:
    idx: int
    title: str
    level: int  # 0 = the unit (chapter) itself, 1 = top-level section, ...
    page: int  # PDF page (1-based) where it starts
    unit: int  # index into Book.units
    path: list[str]  # breadcrumb, chapter first


@dataclass
class Unit:
    """A chapter-sized piece of the book; becomes one file in the library."""

    idx: int
    title: str
    kind: str  # chapter | appendix | part | front | back
    part: str | None
    start_page: int
    end_page: int = 0
    file: str = ""  # library-relative path, filled by library.py


@dataclass
class Paragraph:
    page: int
    text: str
    section: int  # index into Book.sections
    heading: bool = False


@dataclass
class Book:
    slug: str
    title: str
    file: str
    page_count: int
    page_offset: int | None  # pdf_page = printed_page + offset
    index_page: int | None  # first page of the back-of-book index
    units: list[Unit] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)
    paragraphs: list[Paragraph] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Book":
        return cls(
            **{k: v for k, v in d.items() if k not in ("units", "sections", "paragraphs")},
            units=[Unit(**u) for u in d["units"]],
            sections=[Section(**s) for s in d["sections"]],
            paragraphs=[Paragraph(**p) for p in d["paragraphs"]],
        )


# ---------------------------------------------------------------------------
# Page-level helpers
# ---------------------------------------------------------------------------

_DIGITS = re.compile(r"\d+")
_PAGE_NUM_ONLY = re.compile(r"^[\divxlc|\s ]+$", re.I)


def _text_blocks(page: pymupdf.Page) -> list[str]:
    # block tuple: (x0, y0, x1, y1, text, block_no, block_type); type 1 = image
    return [b[4] for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]


def _edge_key(text: str) -> str:
    return _DIGITS.sub("#", norm_key(text))


def _detect_page_offset(pages: list[list[str]]) -> int | None:
    """Most common (pdf_page - printed_page) among numbers in short edge blocks."""
    votes: Counter[int] = Counter()
    for i, blocks in enumerate(pages):
        for b in blocks[:2] + blocks[-2:]:
            if len(b) > 60:
                continue
            for m in _DIGITS.finditer(b):
                n = int(m.group())
                if 0 < n <= i + 1:
                    votes[i + 1 - n] += 1
    if not votes:
        return None
    offset, count = votes.most_common(1)[0]
    return offset if count >= 10 else None


def _strip_running_heads(pages: list[list[str]]) -> list[list[str]]:
    """Drop headers/footers: edge blocks that repeat across pages."""
    counts: Counter[str] = Counter()
    for blocks in pages:
        for b in set(blocks[:2] + blocks[-2:]):
            counts[_edge_key(b)] += 1
    out = []
    for blocks in pages:
        n = len(blocks)
        kept = []
        for j, b in enumerate(blocks):
            at_edge = j < 2 or j >= n - 2
            if at_edge and (_PAGE_NUM_ONLY.match(b) or (counts[_edge_key(b)] >= 3 and len(b) < 120)):
                continue
            kept.append(b)
        out.append(kept)
    return out


# ---------------------------------------------------------------------------
# Structure from the outline
# ---------------------------------------------------------------------------


def _build_structure(toc: list[list], page_count: int, index_page: int | None) -> tuple[list[Unit], list[Section]]:
    units: list[Unit] = []
    sections: list[Section] = []
    part: str | None = None
    unit: Unit | None = None
    unit_level = 1
    stack: list[tuple[int, str]] = []  # (level, title) of open sections inside the unit
    last_page = 1
    top_is_part = False
    limit = (index_page or page_count + 1) - 1

    for level, raw_title, page in toc:
        title = " ".join(raw_title.split())
        page = page if page and page > 0 else last_page
        last_page = page
        if page > limit:
            break

        def new_unit(kind: str) -> Unit:
            nonlocal unit, unit_level, stack
            unit = Unit(idx=len(units), title=title, kind=kind, part=part if kind in ("chapter", "part") else None,
                        start_page=page)
            units.append(unit)
            unit_level = level
            stack = []
            sections.append(Section(len(sections), title, 0, page, unit.idx, [title]))
            return unit

        if level == 1:
            top_is_part = bool(PART_RE.match(title))
        # "Chapter 3" nested under a non-part entry (e.g. per-chapter
        # "Discussion Questions") is a section, not a new chapter.
        nested_chapter = CHAPTER_RE.match(title) and level > 1 and not top_is_part

        if SKIP_TITLES.match(title) and level == 1:
            unit = None
        elif PART_RE.match(title):
            part = title
            new_unit("part")
        elif CHAPTER_RE.match(title) and not nested_chapter:
            if title.lower().startswith("appendix"):
                part = None
                new_unit("appendix")
            else:
                new_unit("chapter")
        elif level == 1 or unit is None or level <= unit_level:
            part = None
            new_unit("front" if not any(u.kind == "chapter" for u in units) else "back")
        else:
            rel = level - unit_level
            stack = [s for s in stack if s[0] < rel] + [(rel, title)]
            sections.append(Section(len(sections), title, rel, page, unit.idx, [unit.title] + [t for _, t in stack]))

    _set_end_pages(units, limit)
    return units, sections


def _set_end_pages(units: list[Unit], limit: int) -> None:
    for i, u in enumerate(units):
        nxt = units[i + 1].start_page if i + 1 < len(units) else limit + 1
        u.end_page = max(u.start_page, nxt - 1)


def _repair_chapter_starts(units: list[Unit], sections: list[Section], raw_pages: list[list[str]], limit: int) -> None:
    """Fix outlines whose chapter bookmarks point at the wrong page.

    Symptom: a chapter starts on the same page as another unit, or far before
    its first section. We then look for the first page whose running head says
    "Chapter N" and take the page before it (chapter openers have no running
    head).
    """
    starts = Counter(u.start_page for u in units)
    for i, u in enumerate(units):
        m = CHAPTER_RE.match(u.title)
        if not m:
            continue
        children = [s.page for s in sections if s.unit == u.idx and s.level > 0]
        first_child = min(children) if children else None
        broken = starts[u.start_page] > 1 or (first_child and first_child - u.start_page > 12)
        if not broken:
            continue
        lo = units[i - 1].start_page + 1 if i else 1
        hi = first_child or (units[i + 1].start_page if i + 1 < len(units) else limit)
        pat = re.compile(rf"\b{m.group(1)}\s+{re.escape(m.group(2))}\b", re.I)
        for p in range(max(lo, u.start_page), hi + 1):
            blocks = raw_pages[p - 1]
            if any(len(b) < 60 and pat.search(b) for b in blocks[:2] + blocks[-2:]):
                u.start_page = max(p - 1, lo)
                break
        else:
            if first_child:
                u.start_page = max(first_child - 1, lo)
        sections[[s.idx for s in sections if s.unit == u.idx and s.level == 0][0]].page = u.start_page
    _set_end_pages(units, limit)


def _title_key(title: str) -> str:
    """Heading text as it appears on the page ("Chapter 3. Modularity" -> "modularity")."""
    return norm_key(re.sub(r"^(chapter|appendix|part)\s+\S+[.:]?\s*", "", title, flags=re.I)) or norm_key(title)


def _assign_paragraphs(pages: list[list[str]], sections: list[Section], units: list[Unit]) -> list[Paragraph]:
    """Walk pages in order, switching the current section where its heading appears."""
    by_page: dict[int, list[Section]] = {}
    for s in sections:
        by_page.setdefault(s.page, []).append(s)
    covered = set()
    for u in units:
        covered.update(range(u.start_page, u.end_page + 1))

    paras: list[Paragraph] = []
    current: Section | None = None
    for pno in range(1, len(pages) + 1):
        texts = [clean_block(b) for b in pages[pno - 1]]
        starts = by_page.get(pno, [])
        # Find where each section starting on this page begins (first block whose
        # text starts with the heading); unmatched headings switch at page top.
        switch_at: dict[int, Section] = {}
        cursor = 0
        for s in starts:
            key = _title_key(s.title)
            hit = next((j for j in range(cursor, len(texts)) if key and norm_key(texts[j]).startswith(key[:60])), None)
            if hit is None:
                hit = cursor
            switch_at[hit] = s  # several headings on one block: the deepest (last) wins
            cursor = hit
        for j, t in enumerate(texts):
            heading = False
            if j in switch_at:
                current = switch_at[j]
                key = _title_key(current.title)
                heading = bool(key) and len(t) < 160 and norm_key(t).startswith(key[:40])
            if current is None or pno not in covered or not t:
                continue
            paras.append(Paragraph(page=pno, text=t, section=current.idx, heading=heading))
    return paras


def extract_book(pdf_path: Path, on_page=None) -> Book:
    """Extract one PDF. `on_page(done, total)` is called as pages are read (for progress bars)."""
    doc = pymupdf.open(pdf_path)
    toc = doc.get_toc()
    title = (doc.metadata or {}).get("title") or pdf_path.stem
    index_page = next((p for lvl, t, p in toc if t.strip().lower() == "index"), None)

    raw_pages = []
    for i, page in enumerate(doc, 1):
        raw_pages.append(_text_blocks(page))
        if on_page and (i % 10 == 0 or i == doc.page_count):
            on_page(i, doc.page_count)
    offset = _detect_page_offset(raw_pages)
    pages = _strip_running_heads(raw_pages)

    if not toc:  # no outline: treat the whole book as a single unit
        toc = [[1, title, 1]]
    units, sections = _build_structure(toc, doc.page_count, index_page)
    _repair_chapter_starts(units, sections, raw_pages, (index_page or doc.page_count + 1) - 1)
    paragraphs = _assign_paragraphs(pages, sections, units)

    return Book(
        slug=slugify(title, 48),
        title=title,
        file=pdf_path.name,
        page_count=doc.page_count,
        page_offset=offset,
        index_page=index_page,
        units=units,
        sections=sections,
        paragraphs=paragraphs,
    )


def printed_page(book: Book, pdf_page: int) -> int | None:
    if book.page_offset is None:
        return None
    n = pdf_page - book.page_offset
    return n if n > 0 else None
