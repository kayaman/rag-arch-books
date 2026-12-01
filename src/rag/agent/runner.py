"""Wiring: build the callback stack for a run."""

from __future__ import annotations

import asyncio

from rag.agent.callbacks import (
    AgentCallback,
    CallbackManager,
    CitationCollector,
    ConsoleCallback,
    LoggingCallback,
    ResultLimitGuard,
    TraceRecorder,
    UsageTracker,
)
from rag.agent.loop import Agent, Conversation
from rag.agent.tools import Toolkit
from rag.config import settings


def default_callbacks(*emitters: AgentCallback) -> CallbackManager:
    """Interceptors and contributors first, emitters last (they read result.extras)."""
    return CallbackManager([
        ResultLimitGuard(),
        UsageTracker(),
        CitationCollector(),
        TraceRecorder(settings.traces_dir),
        LoggingCallback(),
        *emitters,
    ])


async def ask_in_terminal(question: str, effort: str | None = None) -> int:
    toolkit = await asyncio.to_thread(Toolkit.load)
    agent = Agent(toolkit, effort=effort or settings.effort)
    result = await agent.run(Conversation(), question, default_callbacks(ConsoleCallback()))
    return 0 if result.stop_reason != "error" else 1
