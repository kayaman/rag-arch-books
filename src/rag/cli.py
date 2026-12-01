"""Command line: `uv run rag ingest | serve | ask "question"`."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag", description="Agentic RAG over your PDF library")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="build the library, chunks, graph and vectors from data/pdfs")
    p_ing.add_argument("--no-embed", action="store_true", help="skip the Voyage embedding step")

    p_srv = sub.add_parser("serve", help="start the chat UI")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--reload", action="store_true")

    p_ask = sub.add_parser("ask", help="ask one question in the terminal, printing every step")
    p_ask.add_argument("question", nargs="+")
    p_ask.add_argument("--effort", default=None)

    args = parser.parse_args()

    from rag.logs import setup_logging

    # The terminal `ask` already prints every step, so keep its log output quiet.
    setup_logging("warning" if args.cmd == "ask" and "RAG_LOG_LEVEL" not in os.environ else None)

    if args.cmd == "ingest":
        from rag.ingest.pipeline import run

        run(embed=not args.no_embed)
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("rag.server:app", host=args.host, port=args.port, reload=args.reload)
    elif args.cmd == "ask":
        from rag.agent.runner import ask_in_terminal

        sys.exit(asyncio.run(ask_in_terminal(" ".join(args.question), effort=args.effort)))
