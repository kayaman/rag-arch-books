"""Logging: readable lines in the terminal plus a rotating file.

    RAG_LOG_LEVEL=debug uv run rag serve    # full request/response payloads

Files go to data/logs/rag.log (5 MB x 5 files).
"""

from __future__ import annotations

import logging
import logging.handlers
import os

from rag.config import settings

FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(level: str | None = None) -> logging.Logger:
    level_name = (level or os.environ.get("RAG_LOG_LEVEL", "info")).upper()
    lvl = getattr(logging, level_name, logging.INFO)
    root = logging.getLogger("rag")
    if getattr(root, "_rag_configured", False):
        root.setLevel(lvl)
        return root
    root.setLevel(lvl)
    root.propagate = False  # don't duplicate into uvicorn's handlers

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(FORMAT, "%H:%M:%S"))
    root.addHandler(console)

    log_dir = settings.data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    file = logging.handlers.RotatingFileHandler(log_dir / "rag.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    file.setFormatter(logging.Formatter(FORMAT))
    root.addHandler(file)

    root._rag_configured = True  # type: ignore[attr-defined]
    return root
