"""Structure-aware chunking, written from scratch.

Design choices, and why:

* **Paragraphs are the atoms.** PDF text blocks map closely to paragraphs, so
  we pack whole paragraphs into chunks and only fall back to sentence splits
  (and then word splits) for paragraphs that are too long on their own.
* **Chunks never cross a chapter**, and they break at section boundaries
  unless the chunk so far is too small to stand alone, in which case it
  absorbs the next section's start rather than becoming a 20-word fragment.
* **Overlap is sentence-aligned**: the next chunk starts with the last
  ~`overlap` words of complete sentences from the previous one, so a fact that
  straddles a boundary is retrievable from either side.
* **Contextual header**: the text we embed is prefixed with
  "Book > Chapter > Section". A paragraph that says "this pattern" is much
  easier to retrieve when the vector also knows which pattern the section is
  about.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from rag.config import settings
from rag.ingest.extract import Book, printed_page
from rag.text import word_count

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?:;])[\"”’)]?\s+(?=[A-Z0-9\"“(])")


@dataclass
class Chunk:
    id: str
    book: str  # slug
    book_title: str
    unit: int
    chapter: str
    section_path: list[str]
    page_start: int
    page_end: int
    printed_start: int | None
    printed_end: int | None
    text: str
    words: int
    file: str  # library path of the chapter file

    @property
    def header(self) -> str:
        return " > ".join([self.book_title, *self.section_path])

    def embedding_text(self) -> str:
        return f"{self.header}\n\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _split_long(text: str, max_words: int) -> list[str]:
    """Break an oversized paragraph into sentence groups of <= max_words."""
    pieces: list[str] = []
    buf: list[str] = []
    n = 0
    for sent in split_sentences(text):
        w = word_count(sent)
        if w > max_words:  # pathological "sentence" (code, tables): hard split by words
            words = sent.split()
            for i in range(0, len(words), max_words):
                pieces.append(" ".join(words[i : i + max_words]))
            continue
        if n + w > max_words and buf:
            pieces.append(" ".join(buf))
            buf, n = [], 0
        buf.append(sent)
        n += w
    if buf:
        pieces.append(" ".join(buf))
    return pieces


def _overlap_tail(text: str, overlap_words: int) -> str:
    """The last complete sentences of `text` totalling <= overlap_words."""
    if overlap_words <= 0:
        return ""
    tail: list[str] = []
    n = 0
    for sent in reversed(split_sentences(text)):
        w = word_count(sent)
        if n + w > overlap_words:
            break
        tail.insert(0, sent)
        n += w
    return " ".join(tail)


def chunk_book(
    book: Book,
    *,
    target_words: int = settings.chunk_target_words,
    max_words: int = settings.chunk_max_words,
    overlap_words: int = settings.chunk_overlap_words,
    min_words: int = 80,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    sections = book.sections

    for unit in book.units:
        paras = [p for p in book.paragraphs if sections[p.section].unit == unit.idx and not p.heading]
        if not paras:
            continue

        buf: list[tuple[str, int]] = []  # (text, page)
        buf_words = 0
        buf_section = paras[0].section

        def flush(carry_overlap: bool) -> None:
            nonlocal buf, buf_words
            if not buf:
                return
            text = "\n\n".join(t for t, _ in buf)
            pages = [p for _, p in buf]
            path = sections[buf_section].path
            chunks.append(
                Chunk(
                    id=f"{book.slug}:{len(chunks):05d}",
                    book=book.slug,
                    book_title=book.title,
                    unit=unit.idx,
                    chapter=unit.title,
                    section_path=path,
                    page_start=min(pages),
                    page_end=max(pages),
                    printed_start=printed_page(book, min(pages)),
                    printed_end=printed_page(book, max(pages)),
                    text=text,
                    words=word_count(text),
                    file=unit.file,
                )
            )
            tail = _overlap_tail(buf[-1][0], overlap_words) if carry_overlap else ""
            buf = [(tail, buf[-1][1])] if tail else []
            buf_words = word_count(tail)

        for para in paras:
            if para.section != buf_section:
                if buf_words >= min_words:
                    flush(carry_overlap=False)  # clean break at a section boundary
                if not buf:
                    buf_section = para.section
            pw = word_count(para.text)
            pieces = _split_long(para.text, max_words) if pw > max_words else [para.text]
            for piece in pieces:
                w = word_count(piece)
                if buf_words + w > target_words and buf_words >= min_words:
                    flush(carry_overlap=True)
                    if not buf:
                        buf_section = para.section
                buf.append((piece, para.page))
                buf_words += w
        flush(carry_overlap=False)

    # Tiny trailing chunks (a lone caption at the end of a chapter) get merged
    # into their predecessor when they share a chapter.
    merged: list[Chunk] = []
    for c in chunks:
        if merged and c.words < 40 and merged[-1].unit == c.unit and merged[-1].words + c.words <= max_words + 60:
            prev = merged[-1]
            prev.text += "\n\n" + c.text
            prev.words += c.words
            prev.page_end = max(prev.page_end, c.page_end)
            prev.printed_end = printed_page(book, prev.page_end)
            continue
        merged.append(c)
    for i, c in enumerate(merged):
        c.id = f"{book.slug}:{i:05d}"
    return merged
