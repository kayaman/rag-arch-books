"""Structure-based search: explore the library like a filesystem.

Three primitives, deliberately close to `ls`, `cat -n` and `grep -rn`:

* list_dir   - what's here? (books -> parts -> chapter files)
* read_file  - read a window of lines, or jump straight to a PDF page
* grep       - regex search with line numbers, scoped to any subtree

All paths are relative to the library root, and resolved paths are checked
to stay inside it: the model's arguments are untrusted input.
"""

from __future__ import annotations

import re
from pathlib import Path


class LibraryFS:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def _resolve(self, rel: str) -> Path:
        rel = (rel or "").strip().lstrip("/")
        if rel in ("", ".", "library"):
            return self.root
        if rel.startswith("library/"):
            rel = rel[len("library/") :]
        p = (self.root / rel).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError(f"path {rel!r} is outside the library")
        if not p.exists():
            # be forgiving: allow a unique prefix match on the last component
            parent = p.parent
            if parent.is_dir():
                cands = [c for c in parent.iterdir() if c.name.startswith(p.name)]
                if len(cands) == 1:
                    return cands[0]
            raise FileNotFoundError(f"{rel!r} does not exist. Use list_dir to see what's available.")
        return p

    def rel(self, p: Path) -> str:
        return str(p.relative_to(self.root)) or "."

    # ------------------------------------------------------------------
    def list_dir(self, path: str = "") -> dict:
        p = self._resolve(path)
        if p.is_file():
            raise ValueError(f"{path!r} is a file; use read_file.")
        entries = []
        for c in sorted(p.iterdir(), key=lambda c: (c.is_file(), c.name)):
            if c.is_dir():
                n = sum(1 for _ in c.rglob("*.md"))
                entries.append({"name": c.name + "/", "type": "dir", "files": n})
            else:
                with open(c) as f:
                    first = f.readline().lstrip("# ").strip()
                    meta = f.readline() + f.readline()
                m = re.search(r"PDF pp\. (\d+)-(\d+)", meta)
                lines = sum(1 for _ in open(c))
                entries.append(
                    {"name": c.name, "type": "file", "title": first, "lines": lines, "pages": f"{m.group(1)}-{m.group(2)}" if m else None}
                )
        return {"path": self.rel(p), "entries": entries}

    def read_file(self, path: str, start_line: int = 1, num_lines: int = 120, page: int | None = None) -> dict:
        p = self._resolve(path)
        if p.is_dir():
            readme = p / "README.md"
            if not readme.exists():
                raise ValueError(f"{path!r} is a directory; use list_dir.")
            p = readme
        lines = p.read_text().splitlines()
        if page is not None:
            marker = re.compile(rf"^\[page {int(page)}\b")
            hit = next((i for i, line in enumerate(lines) if marker.match(line)), None)
            if hit is None:
                pages = [int(m.group(1)) for line in lines if (m := re.match(r"^\[page (\d+)", line))]
                rng = f"{min(pages)}-{max(pages)}" if pages else "none"
                raise ValueError(f"page {page} is not in {self.rel(p)} (this file covers pages {rng})")
            start_line = hit + 1
        num_lines = max(1, min(num_lines, 400))
        start = max(1, start_line)
        window = lines[start - 1 : start - 1 + num_lines]
        return {
            "path": self.rel(p),
            "start_line": start,
            "end_line": start + len(window) - 1,
            "total_lines": len(lines),
            "lines": window,
        }

    def grep(self, pattern: str, path: str = "", max_results: int = 30, context: int = 0, ignore_case: bool = True) -> dict:
        try:
            rx = re.compile(pattern, re.I if ignore_case else 0)
        except re.error as e:
            raise ValueError(f"invalid regex: {e}") from e
        p = self._resolve(path)
        files = [p] if p.is_file() else sorted(p.rglob("*.md"))
        matches, files_with_hits, total = [], 0, 0
        for f in files:
            lines = f.read_text().splitlines()
            hit_here = False
            page = None
            for i, line in enumerate(lines):
                if line.startswith("[page "):
                    page = int(re.match(r"\[page (\d+)", line).group(1))
                if rx.search(line):
                    total += 1
                    hit_here = True
                    if len(matches) < max_results:
                        lo, hi = max(0, i - context), min(len(lines), i + context + 1)
                        snippet = " ".join(lines[lo:hi]) if context else line
                        matches.append({"file": self.rel(f), "line": i + 1, "page": page, "text": snippet[:400]})
            files_with_hits += hit_here
        return {"pattern": pattern, "path": self.rel(p), "files_searched": len(files), "files_matched": files_with_hits, "total_matches": total, "matches": matches}
