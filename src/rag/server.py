"""FastAPI app: chat API (Server-Sent Events), saved conversations, trace browser, static UI, PDFs."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag.agent.callbacks import StreamingCallback
from rag.agent.loop import Agent, Conversation
from rag.agent.runner import default_callbacks
from rag.agent.tools import Toolkit
from rag.config import settings
from rag.export import answer_markdown, markdown_to_pdf
from rag.ingest.jobs import MAX_UPLOAD_BYTES, JobManager, UploadError
from rag.logs import setup_logging
from rag.research.session import ResearchSession
from rag.store import Store
from rag.text import slugify

WEB_DIR = Path(__file__).parent / "web"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
RUN_ID = re.compile(r"^[0-9A-Za-z_-]{1,80}$")
log = logging.getLogger("rag.server")


class State:
    toolkit: Toolkit
    store: Store
    jobs: JobManager
    conversations: dict[str, Conversation] = {}
    ui_runs: dict[str, list[dict]] = {}  # conversation id -> [{question, effort, asked_at, events}]
    locks: dict[str, asyncio.Lock] = {}


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    state.toolkit = await asyncio.to_thread(Toolkit.load, log.info)
    state.store = Store(settings.data_dir / "rag.db")
    state.jobs = JobManager(on_ready=_reload_toolkit)
    convs, runs = state.store.load()
    for c in convs:
        state.conversations[c["id"]] = Conversation(id=c["id"], messages=c["messages"], title=c["title"], created=c["created"])
    state.ui_runs.update(runs)
    log.info("loaded %d saved conversations from %s", len(convs), state.store.path)
    yield


app = FastAPI(title="Library RAG", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/traces")
async def traces_page():
    return FileResponse(WEB_DIR / "traces.html")


def _reload_toolkit(log) -> dict:
    """Build fresh search indexes from data/ and swap them in (runs in the ingest thread).

    Requests already running keep the toolkit they started with; new ones get the new one.
    """
    tk = Toolkit.load(log)
    state.toolkit = tk
    st = tk.stats()
    return {"books": st["books"], "chunks": st["chunks"], "bm25_vocabulary": st["bm25_vocabulary"],
            "vectors": st["vector_index"]["shape"] if st["vector_index"] else None,
            "concepts": st["graph"]["concepts"], "edges": st["graph"]["edges"]}


@app.post("/api/books")
async def add_book(request: Request, filename: str = "book.pdf"):
    """Upload a PDF (raw request body) and start adding it to the library."""
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"the file is larger than {MAX_UPLOAD_BYTES // 2**20} MB")
    data = await request.body()
    try:
        job = state.jobs.start(data, filename)
    except UploadError as e:
        raise HTTPException(409 if "another book" in str(e) else 400, str(e)) from None
    return job.summary()


@app.get("/api/jobs")
async def list_jobs():
    return [j.summary() for j in sorted(state.jobs.jobs.values(), key=lambda j: -j.created)]


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str):
    job = state.jobs.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")

    async def stream():
        q = state.jobs.subscribe(job)
        try:
            yield _sse({"type": "job", **job.summary()})
            while (ev := await q.get()) is not None:
                yield _sse(ev)
            yield _sse({"type": "job", **job.summary()})
        finally:
            state.jobs.unsubscribe(job, q)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/info")
async def info():
    tk = state.toolkit
    return {
        "model": settings.claude_model,
        "effort": settings.effort,
        "efforts": EFFORTS,
        "web_search": settings.web_search,
        "anthropic_key": bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")),
        "voyage_key": bool(os.environ.get("VOYAGE_API_KEY")),
        "stats": tk.stats(),
        "books": [{"slug": b.slug, "title": b.title, "pages": b.page_count, "chapters": b.chapters} for b in sorted(tk.corpus.books.values(), key=lambda b: b.title)],
        "tools": [{"name": t.name, "family": t.family, "description": t.description} for t in tk.tools.values()],
    }


@app.get("/api/conversations")
async def list_conversations():
    convs = sorted(state.conversations.values(), key=lambda c: -c.created)
    return [{"id": c.id, "title": c.title, "created": c.created, "turns": len(state.ui_runs.get(c.id, []))} for c in convs]


@app.get("/api/conversations/{cid}")
async def get_conversation(cid: str):
    if cid not in state.conversations:
        raise HTTPException(404, "no such conversation")
    return {"id": cid, "title": state.conversations[cid].title, "runs": state.ui_runs.get(cid, [])}


@app.delete("/api/conversations/{cid}")
async def delete_conversation(cid: str):
    if state.locks.get(cid) and state.locks[cid].locked():
        raise HTTPException(409, "this conversation is still answering a question")
    state.conversations.pop(cid, None)
    state.ui_runs.pop(cid, None)
    await asyncio.to_thread(state.store.delete, cid)
    return {"ok": True}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None
    effort: str | None = None
    web: bool | None = None  # allow web search for this question (default: RAG_WEB_SEARCH)
    mode: Literal["chat", "research"] = "chat"  # research: the choreographed team of subagents


@app.post("/api/chat")
async def chat(req: ChatRequest):
    effort = req.effort if req.effort in EFFORTS else settings.effort
    conv = state.conversations.get(req.conversation_id or "")
    if conv is None:
        conv = Conversation()
        state.conversations[conv.id] = conv
    lock = state.locks.setdefault(conv.id, asyncio.Lock())
    if lock.locked():
        raise HTTPException(409, "this conversation is already answering a question")

    queue: asyncio.Queue = asyncio.Queue()
    record = {"question": req.message, "effort": effort, "asked_at": time.time(), "events": [], "mode": req.mode}
    web = settings.web_search if req.web is None else req.web
    toolkit = state.toolkit
    # Register the run now so the browser learns its index (used for export).
    runs = state.ui_runs.setdefault(conv.id, [])
    runs.append(record)
    run_index = len(runs) - 1

    async def run():
        async with lock:
            try:
                sink = lambda ev: _record(record["events"], ev)  # noqa: E731
                if req.mode == "research":
                    root = StreamingCallback(queue, sink=sink)
                    session = ResearchSession(
                        toolkit, web=web, effort=effort, emit=root.emit,
                        scoped_emitters=lambda scope: [StreamingCallback(queue, sink=sink, scope=scope, t0=root.t0)])
                    await session.run(conv, req.message)
                else:
                    streaming = StreamingCallback(queue, sink=sink)
                    await Agent(toolkit, effort=effort, web_search=web).run(conv, req.message, default_callbacks(streaming))
            finally:
                # Saved even if the browser went away; a cancelled run was already rolled back.
                try:
                    await asyncio.to_thread(state.store.save, conv, run_index, record)
                except Exception:
                    log.exception("could not save conversation %s", conv.id)
                await queue.put(None)

    async def events():
        yield _sse({"type": "conversation", "id": conv.id, "run_index": run_index})
        task = asyncio.create_task(run())
        try:
            while (ev := await queue.get()) is not None:
                yield _sse(ev)
        finally:
            if not task.done():  # client went away: stop the run (history is rolled back)
                task.cancel()

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/conversations/{cid}/runs/{idx}/export")
async def export_run(cid: str, idx: int, format: Literal["md", "pdf"] = "md"):
    """Download one answer as Markdown or PDF."""
    runs = state.ui_runs.get(cid, [])
    if not 0 <= idx < len(runs):
        raise HTTPException(404, "no such answer")
    run = runs[idx]
    try:
        md = answer_markdown(run)
    except ValueError as e:
        raise HTTPException(409, str(e)) from None
    name = slugify(run["question"], 60) or "answer"
    if format == "md":
        return Response(md, media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}.md"'})
    pdf_bytes = await asyncio.to_thread(markdown_to_pdf, md, run["question"])
    return Response(pdf_bytes, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{name}.pdf"'})


def _trace_summary(path: Path) -> dict | None:
    """First and last line of a trace file: enough for the list view."""
    try:
        with open(path, "rb") as f:
            first = json.loads(f.readline())
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            last = json.loads(f.read().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return None
    done = last.get("event") == "run_end"
    usage = (last.get("extras") or {}).get("usage") or {}
    return {
        "run_id": first.get("run_id") or path.stem,
        "question": first.get("question"),
        "started_at": first.get("started_at") or path.stat().st_mtime,
        "model": (first.get("config") or {}).get("model"),
        "status": (last.get("stop_reason") or "done") if done else ("error" if last.get("event") == "error" else "incomplete"),
        "duration_ms": last.get("duration_ms") if done else None,
        "llm_calls": last.get("iterations") if done else None,
        "tool_calls": last.get("tool_calls") if done else None,
        "cost_usd": usage.get("cost_usd"),
        "bytes": size,
    }


@app.get("/api/traces")
async def list_traces(limit: int = 200):
    def scan():
        files = sorted(settings.traces_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
        return [t for t in (_trace_summary(p) for p in files) if t]
    return await asyncio.to_thread(scan) if settings.traces_dir.exists() else []


@app.get("/api/traces/{run_id}")
async def get_trace(run_id: str):
    if not RUN_ID.match(run_id):
        raise HTTPException(400, "bad run id")
    path = settings.traces_dir / f"{run_id}.jsonl"
    if not path.exists():
        raise HTTPException(404, "no such trace")
    lines = (await asyncio.to_thread(path.read_text)).splitlines()
    return {"run_id": run_id, "events": [json.loads(line) for line in lines if line.strip()]}


def _record(events: list[dict], ev: dict) -> None:
    """Keep a replayable copy of the run, merging streamed deltas into one event."""
    # Research subagents stream concurrently, so a delta merges only into the
    # latest delta of the same subagent run (scope) and LLM call.
    if ev["type"] in ("thinking_delta", "text_delta"):
        run = (ev.get("scope") or {}).get("run")
        for last in reversed(events[-12:]):
            if (last.get("scope") or {}).get("run") != run:
                continue
            if last["type"] == ev["type"] and last["iteration"] == ev["iteration"]:
                last["text"] += ev["text"]
                return
            break
        events.append(dict(ev))
    else:
        events.append(dict(ev))


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False, default=str)}\n\n"


@app.get("/pdf/{slug}")
async def pdf(slug: str):
    book = state.toolkit.corpus.books.get(slug)
    if not book:
        raise HTTPException(404, "unknown book")
    path = (settings.pdf_dir / book.file).resolve()
    if not path.is_relative_to(settings.pdf_dir.resolve()) or not path.exists():
        raise HTTPException(404, "pdf not found")
    return FileResponse(path, media_type="application/pdf")
