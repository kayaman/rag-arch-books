"""Add a PDF to the running library, with live progress.

    upload -> validate -> save to data/pdfs -> pipeline (extract the new book,
    rebuild chunks / graph, embed its chunks) -> reload search indexes

One job runs at a time, in a background thread. Every progress event is kept
on the job (so a page that reconnects can replay it) and pushed to live
subscribers (asyncio queues fed thread-safely).
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pymupdf

from rag.config import settings
from rag.ingest import pipeline
from rag.ingest.progress import Progress

MAX_UPLOAD_BYTES = 250 * 1024 * 1024


class UploadError(ValueError):
    """The upload can't be accepted; the message is shown to the user."""


@dataclass
class Job:
    id: str
    filename: str
    size: int
    status: str = "queued"  # queued | running | done | error
    created: float = field(default_factory=time.time)
    events: list[dict] = field(default_factory=list)
    book: dict | None = None  # {slug, title} once known
    error: str | None = None

    def summary(self) -> dict:
        return {"id": self.id, "filename": self.filename, "size": self.size, "status": self.status,
                "created": self.created, "book": self.book, "error": self.error}


def safe_filename(name: str) -> str:
    base = Path(name or "book.pdf").name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(base).stem).strip("-.")[:80] or "book"
    return f"{stem}.pdf"


def inspect_pdf(path: Path) -> dict:
    """Open the PDF and describe it; raise UploadError if it can't be ingested."""
    try:
        doc = pymupdf.open(path)
    except Exception as e:
        raise UploadError(f"not a readable PDF ({e})") from None
    if doc.needs_pass:
        raise UploadError("the PDF is password-protected")
    if doc.page_count == 0:
        raise UploadError("the PDF has no pages")
    sample = range(0, doc.page_count, max(1, doc.page_count // 20))
    chars = sum(len(doc[i].get_text()) for i in sample)
    if chars < 200:
        raise UploadError("the PDF has no text layer (a scanned book?); OCR isn't supported")
    meta = doc.metadata or {}
    toc = doc.get_toc()
    return {"title": meta.get("title") or path.stem, "author": meta.get("author") or None, "pages": doc.page_count,
            "outline_entries": len(toc), "has_index": any(t.strip().lower() == "index" for _, t, _ in toc),
            "text_chars_sampled": chars}


class JobManager:
    def __init__(self, on_ready: Callable[[Callable[[str], None]], None]):
        """on_ready(log) reloads the search indexes; it runs in the job thread after the pipeline."""
        self.on_ready = on_ready
        self.jobs: dict[str, Job] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}
        self._lock = threading.Lock()

    def active(self) -> Job | None:
        return next((j for j in self.jobs.values() if j.status in ("queued", "running")), None)

    def start(self, data: bytes, filename: str) -> Job:
        if self.active():
            raise UploadError("another book is being added; wait for it to finish")
        if len(data) > MAX_UPLOAD_BYTES:
            raise UploadError(f"the file is larger than {MAX_UPLOAD_BYTES // 2**20} MB")
        if not data.startswith(b"%PDF"):
            raise UploadError("that file isn't a PDF")
        job = Job(uuid.uuid4().hex[:10], safe_filename(filename), len(data))
        self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job, data), name=f"ingest-{job.id}", daemon=True).start()
        return job

    # -- events ----------------------------------------------------------------
    def _emit(self, job: Job, ev: dict) -> None:
        with self._lock:
            job.events.append(ev)
            subs = list(self._subscribers.get(job.id, []))
        for loop, q in subs:
            loop.call_soon_threadsafe(q.put_nowait, ev)

    def subscribe(self, job: Job) -> asyncio.Queue:
        """A queue that receives every past event, then live ones, then None at the end."""
        q: asyncio.Queue = asyncio.Queue()
        with self._lock:
            for ev in job.events:
                q.put_nowait(ev)
            if job.status in ("done", "error"):
                q.put_nowait(None)
            else:
                self._subscribers.setdefault(job.id, []).append((asyncio.get_running_loop(), q))
        return q

    def unsubscribe(self, job: Job, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers[job.id] = [s for s in self._subscribers.get(job.id, []) if s[1] is not q]

    def _finish(self, job: Job) -> None:
        with self._lock:
            subs = self._subscribers.pop(job.id, [])
        for loop, q in subs:
            loop.call_soon_threadsafe(q.put_nowait, None)

    # -- the job ---------------------------------------------------------------
    def _run(self, job: Job, data: bytes) -> None:
        job.status = "running"
        current = {"step": None}

        def emit(ev: dict) -> None:
            if ev.get("type") == "step" and ev.get("status") == "running":
                current["step"] = ev["step"]
            self._emit(job, ev)

        p = Progress(emit)
        target: Path | None = None
        try:
            with p.step("validate", "Check the PDF") as st:
                digest = hashlib.sha256(data).hexdigest()
                for existing in settings.pdf_dir.glob("*.pdf"):
                    if existing.stat().st_size == len(data) and hashlib.sha256(existing.read_bytes()).hexdigest() == digest:
                        raise UploadError(f"this PDF is already in the library ({existing.name})")
                target = settings.pdf_dir / job.filename
                n = 2
                while target.exists():
                    target = settings.pdf_dir / f"{Path(job.filename).stem}-{n}.pdf"
                    n += 1
                target.write_bytes(data)
                info = inspect_pdf(target)
                job.book = {"title": info["title"]}
                st.done(f"{info['pages']} pages, {info['outline_entries']} outline entries"
                        + ("" if info["has_index"] else ", no back-of-book index"),
                        file=target.name, size=len(data), sha256=digest[:16], **info)

            manifest = pipeline.run(embed=True, progress=p, focus=target)
            slug = manifest.get("focus")
            job.book = {"slug": slug, "title": next((b["title"] for b in manifest["books"] if b["slug"] == slug), job.book["title"])}
            self._reload(p)
            job.status = "done"
            p.event(type="done", book=job.book, duration_s=round(time.time() - job.created, 1))
        except Exception as e:
            job.status, job.error = "error", str(e) if isinstance(e, UploadError) else f"{type(e).__name__}: {e}"
            unreadable = current["step"] in ("validate", "extract", "index_terms")
            if unreadable and target is not None and target.exists():
                target.unlink()  # a PDF that can't be read would break every later rebuild
            elif target is not None:
                # The book was read and the index files on disk already include it:
                # keep it and make the running app match the disk.
                job.error += " The book was kept; run `uv run rag ingest` to finish any missing steps."
                try:
                    self._reload(p)
                except Exception:
                    pass
            p.event(type="error", message=job.error, step=current["step"], removed_file=unreadable)
        finally:
            self._finish(job)

    def _reload(self, p: Progress) -> None:
        with p.step("reload", "Reload the search indexes") as st:
            stats = self.on_ready(st.log)
            st.done("the new book is searchable now", **(stats or {}))
