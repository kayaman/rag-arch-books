"""Central configuration: paths, model names, tunables.

Everything can be overridden from the environment (or a `.env` file in the
project root), so nothing here needs editing for normal use.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
# The Voyage SDK reads VOYAGE_API_KEY; accept the common misspelling too.
if not os.environ.get("VOYAGE_API_KEY") and os.environ.get("VOYAGER_API_KEY"):
    os.environ["VOYAGE_API_KEY"] = os.environ["VOYAGER_API_KEY"]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # --- paths -------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    pdf_dir: Path = field(default_factory=lambda: Path(_env("RAG_PDF_DIR", str(PROJECT_ROOT / "data" / "pdfs"))))

    @property
    def index_dir(self) -> Path:
        """Machine-readable artifacts: chunks, BM25, vectors, graph."""
        return self.data_dir / "index"

    @property
    def library_dir(self) -> Path:
        """Human/agent-readable markdown tree the structure tools explore."""
        return self.data_dir / "library"

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"

    # --- models --------------------------------------------------------------
    claude_model: str = _env("RAG_CLAUDE_MODEL", "claude-sonnet-5-5")
    effort: str = _env("RAG_EFFORT", "medium")  # low | medium | high | xhigh | max
    max_agent_iterations: int = int(_env("RAG_MAX_ITERATIONS", "16"))
    # From-scratch web search (DuckDuckGo results + our own page reader). The UI
    # can switch it off per question; this is the default.
    web_search: bool = _env("RAG_WEB_SEARCH", "1").lower() not in ("0", "false", "no", "off")
    web_fetch_pages: int = int(_env("RAG_WEB_FETCH_PAGES", "3"))  # result pages read per search

    # --- research mode (choreographed subagents, see rag/research/) -----------
    research_max_rounds: int = int(_env("RAG_RESEARCH_MAX_ROUNDS", "2"))  # critique rounds
    research_budget_usd: float = float(_env("RAG_RESEARCH_BUDGET_USD", "0.40"))  # hard stop per question
    research_min_score: int = int(_env("RAG_RESEARCH_MIN_SCORE", "7"))  # every rubric score must reach this
    research_concurrency: int = int(_env("RAG_RESEARCH_CONCURRENCY", "3"))  # subagents running at once
    research_worker_model: str = _env("RAG_RESEARCH_WORKER_MODEL", _env("RAG_CLAUDE_MODEL", "claude-sonnet-5-5"))
    research_worker_effort: str = _env("RAG_RESEARCH_WORKER_EFFORT", "low")
    research_critic_effort: str = _env("RAG_RESEARCH_CRITIC_EFFORT", "medium")

    voyage_model: str = _env("RAG_VOYAGE_MODEL", "voyage-4")
    embedding_dim: int = int(_env("RAG_EMBED_DIM", "1024"))
    embed_batch_size: int = int(_env("RAG_EMBED_BATCH", "128"))  # chunks per request
    embed_concurrency: int = int(_env("RAG_EMBED_CONCURRENCY", "6"))  # requests in flight

    # --- chunking ------------------------------------------------------------
    chunk_target_words: int = int(_env("RAG_CHUNK_WORDS", "320"))
    chunk_max_words: int = int(_env("RAG_CHUNK_MAX_WORDS", "420"))
    chunk_overlap_words: int = int(_env("RAG_CHUNK_OVERLAP", "60"))


settings = Settings()

# Claude list prices, $ per million tokens. Used only for the cost readout.
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
}
