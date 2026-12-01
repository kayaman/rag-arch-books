"""Structured progress events for ingestion.

The pipeline reports what it is doing as plain dicts:

    {"type": "step", "step": "extract", "status": "running", "title": "...", "t": 120}
    {"type": "progress", "step": "extract", "done": 40, "total": 300, "label": "pages"}
    {"type": "log", "step": "extract", "message": "..."}
    {"type": "step", "step": "extract", "status": "done", "detail": {...}, "duration_ms": 950}

The terminal prints them (`printer`), the web UI streams them live (SSE).
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Callable

Emit = Callable[[dict], None]


class StepHandle:
    def __init__(self, progress: "Progress", step: str):
        self._p, self.step = progress, step
        self.detail: dict = {}
        self.message: str | None = None
        self.status = "done"
        self._last_pct = -1

    def progress(self, done: int, total: int, label: str = "") -> None:
        pct = int(100 * done / max(total, 1))
        if pct != self._last_pct or done == total:  # at most ~100 events per step
            self._last_pct = pct
            self._p._emit(type="progress", step=self.step, done=done, total=total, label=label)

    def log(self, message: str) -> None:
        self._p._emit(type="log", step=self.step, message=message)

    def done(self, message: str | None = None, **detail) -> None:
        self.message = message
        self.detail.update(detail)

    def skip(self, message: str) -> None:
        self.status, self.message = "skipped", message


class Progress:
    def __init__(self, emit: Emit | None = None):
        self._emit_fn = emit or (lambda ev: None)
        self.t0 = time.time()

    def _emit(self, **ev) -> None:
        ev["t"] = int((time.time() - self.t0) * 1000)
        self._emit_fn(ev)

    def event(self, **ev) -> None:
        self._emit(**ev)

    @contextmanager
    def step(self, step: str, title: str):
        start = time.time()
        self._emit(type="step", step=step, status="running", title=title)
        handle = StepHandle(self, step)
        try:
            yield handle
        except Exception as e:
            self._emit(type="step", step=step, status="error", title=title, error=f"{type(e).__name__}: {e}",
                       duration_ms=int((time.time() - start) * 1000))
            raise
        self._emit(type="step", step=step, status=handle.status, title=title, message=handle.message,
                   detail=handle.detail, duration_ms=int((time.time() - start) * 1000))


def printer(ev: dict) -> None:
    """Terminal rendering of progress events (used by `rag ingest`)."""
    if ev["type"] == "step":
        if ev["status"] == "running":
            print(f"[{ev['step']}] {ev['title']} ...", flush=True)
        elif ev["status"] == "error":
            print(f"      FAILED: {ev['error']}", flush=True)
        else:
            tail = f" ({ev['duration_ms'] / 1000:.1f}s)" if ev.get("duration_ms", 0) >= 100 else ""
            print(f"      {ev.get('message') or ev['status']}{tail}", flush=True)
    elif ev["type"] == "log":
        print(f"      {ev['message']}", flush=True)
    elif ev["type"] == "progress" and ev["total"] > 1 and (ev["done"] == ev["total"] or int(100 * ev["done"] / ev["total"]) % 25 == 0):
        print(f"      {ev['label']} {ev['done']}/{ev['total']}", flush=True)
