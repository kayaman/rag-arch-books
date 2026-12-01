"""Materialize the corpus as a browsable markdown tree.

    library/
      README.md                       <- catalog of all books
      fundamentals-of-software-architecture/
        README.md                     <- outline: every chapter/section + pages
        00-preface.md
        part-i-foundations/
          00-part-i-foundations.md
          02-chapter-2-architectural-thinking.md
        ...

This is what the *structure-based* tools (list_dir / read_file / grep)
explore. It's ordinary files on purpose: the agent navigates a book the way a
person flips to the table of contents and then to the chapter, which is
exactly what similarity search can't do ("what does chapter 4 cover?").
"""

from __future__ import annotations

import shutil
from pathlib import Path

from rag.ingest.extract import Book, printed_page
from rag.text import slugify


def _pages_label(book: Book, start: int, end: int) -> str:
    ps, pe = printed_page(book, start), printed_page(book, end)
    label = f"PDF pp. {start}-{end}"
    if ps and pe:
        label += f" (printed {ps}-{pe})"
    return label


def assign_files(book: Book) -> None:
    """Decide each unit's path inside the library (relative to library root)."""
    part_dirs: dict[str, str] = {}
    for u in book.units:
        name = f"{u.idx:02d}-{slugify(u.title)}.md"
        if u.part:
            part_dirs.setdefault(u.part, slugify(u.part))
            u.file = f"{book.slug}/{part_dirs[u.part]}/{name}"
        else:
            u.file = f"{book.slug}/{name}"


def write_book(book: Book, root: Path) -> None:
    book_dir = root / book.slug
    if book_dir.exists():
        shutil.rmtree(book_dir)
    book_dir.mkdir(parents=True)

    by_unit: dict[int, list] = {}
    for p in book.paragraphs:
        by_unit.setdefault(book.sections[p.section].unit, []).append(p)

    # --- one markdown file per unit ----------------------------------------
    for u in book.units:
        path = root / u.file
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# {u.title}",
            "",
            f"> Book: {book.title} | {_pages_label(book, u.start_page, u.end_page)}",
            "",
        ]
        page = None
        section = None
        for p in by_unit.get(u.idx, []):
            if p.section != section:
                section = p.section
                s = book.sections[section]
                if s.level > 0:
                    lines += [f"{'#' * min(s.level + 1, 6)} {s.title}", ""]
            if p.page != page:
                page = p.page
                pp = printed_page(book, page)
                lines += [f"[page {page}{f' / printed {pp}' if pp else ''}]", ""]
            if p.heading:
                continue  # already emitted as a markdown heading
            lines += [p.text, ""]
        path.write_text("\n".join(lines))

    # --- book README: the outline -------------------------------------------
    out = [
        f"# {book.title}",
        "",
        f"- Source PDF: `{book.file}` ({book.page_count} pages)",
        f"- Units (chapter files): {len(book.units)}",
        "",
        "## Outline",
        "",
    ]
    current_part = None
    for u in book.units:
        if u.part != current_part and u.part:
            out.append(f"### {u.part}")
        current_part = u.part
        out.append(f"- **{u.title}** — `{u.file}` — {_pages_label(book, u.start_page, u.end_page)}")
        for s in book.sections:
            if s.unit == u.idx and 0 < s.level <= 2:
                out.append(f"{'  ' * s.level}- {s.title} (p. {s.page})")
    (book_dir / "README.md").write_text("\n".join(out) + "\n")


def write_catalog(books: list[Book], root: Path) -> None:
    out = [
        "# Library catalog",
        "",
        f"{len(books)} books. Each folder has a README.md with the full outline; "
        "chapter files contain `[page N]` markers that match PDF page numbers.",
        "",
        "| Folder | Title | Pages | Chapters |",
        "|---|---|---|---|",
    ]
    for b in sorted(books, key=lambda b: b.title):
        n = sum(1 for u in b.units if u.kind in ("chapter", "appendix"))
        out.append(f"| `{b.slug}/` | {b.title} | {b.page_count} | {n} |")
    (root / "README.md").write_text("\n".join(out) + "\n")
