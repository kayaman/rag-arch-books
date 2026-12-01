"""FastAPI app: chat API (Server-Sent Events) + static UI + PDF passthrough."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag.agent.callbacks import StreamingCallback
from rag.agent.loop import Agent, Conversation
from rag.agent.runner import default_callbacks
from rag.agent.tools import Toolkit
from rag.config import settings

WEB_DIR = Path(__file__).parent / "web"
EFFORTS = ("low", "medium", "high", "xhigh", "max")


class State:
    toolkit: Toolkit
    conversations: dict[str, Conversation] = {}
    ui_runs: dict[str, list[dict]] = {}  # conversation id -> [{question, events}]
    locks: dict[str, asyncio.Lock] = {}


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.toolkit = await asyncio.to_thread(Toolkit.load)
    yield


app = FastAPI(title="Library RAG", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/info")
async def info():
    tk = state.toolkit
    return {
        "model": settings.claude_model,
        "effort": settings.effort,
        "efforts": EFFORTS,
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
    state.conversations.pop(cid, None)
    state.ui_runs.pop(cid, None)
    return {"ok": True}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None
    effort: str | None = None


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
    record = {"question": req.message, "effort": effort, "events": []}
    agent = Agent(state.toolkit, effort=effort)

    async def run():
        async with lock:
            try:
                await agent.run(conv, req.message, default_callbacks(StreamingCallback(queue)))
            finally:
                await queue.put(None)

    async def events():
        yield _sse({"type": "conversation", "id": conv.id})
        task = asyncio.create_task(run())
        try:
            while (ev := await queue.get()) is not None:
                _record(record["events"], ev)
                yield _sse(ev)
        finally:
            if not task.done():  # client went away: stop the run (history is rolled back)
                task.cancel()
            state.ui_runs.setdefault(conv.id, []).append(record)

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _record(events: list[dict], ev: dict) -> None:
    """Keep a replayable copy of the run, merging streamed deltas into one event."""
    last = events[-1] if events else None
    if ev["type"] in ("thinking_delta", "text_delta") and last and last["type"] == ev["type"] and last["iteration"] == ev["iteration"]:
        last["text"] += ev["text"]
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
