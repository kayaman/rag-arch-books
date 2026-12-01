"""Export one answered question as Markdown or PDF.

Both formats are built from the run record the server keeps for each
question (its streamed events), so an export matches what the chat showed:
the answer with its inline citations, the sources the tools returned
(grouped by book), and the searches that produced them.
"""

from __future__ import annotations

import io
import json
import time
from datetime import datetime

import markdown as markdown_lib
import pymupdf

PDF_CSS = """
body { font-family: sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1d2320; }
h1 { font-size: 17pt; margin: 0 0 4pt 0; }
h2 { font-size: 13pt; margin: 14pt 0 4pt 0; }
h3 { font-size: 11.5pt; margin: 10pt 0 3pt 0; }
p, li { margin: 0 0 5pt 0; }
em { color: #4b5852; }
code { font-family: monospace; font-size: 9pt; }
pre { font-family: monospace; font-size: 9pt; background-color: #eef1ee; padding: 6pt; }
table { border-collapse: collapse; margin: 4pt 0 8pt 0; }
th, td { border: 1px solid #b6c0ba; padding: 3pt 5pt; text-align: left; vertical-align: top; font-size: 9.5pt; }
th { background-color: #eef1ee; }
hr { border: 0; border-top: 1px solid #b6c0ba; }
"""


def _run_end(run: dict) -> dict | None:
    # The run's own end, not a research subagent's (those carry a scope).
    return next((e for e in reversed(run.get("events", [])) if e.get("type") == "run_end" and not e.get("scope")), None)


def _page_label(pages: list[tuple[int, int]]) -> str:
    """[(212, 214), (82, 82), (213, 215)] -> 'pp. 82, 212–215' (overlapping or adjacent ranges merge)"""
    merged: list[list[int]] = []
    for a, b in sorted(pages):
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    parts = [str(a) if a == b else f"{a}–{b}" for a, b in merged]
    single = len(parts) == 1 and "–" not in parts[0]
    return ("p. " if single else "pp. ") + ", ".join(parts)


def _sources_by_book(sources: list[dict]) -> list[tuple[str, str]]:
    books: dict[str, list[tuple[int, int]]] = {}
    for s in sources:
        start = s.get("page_start")
        if not start:
            continue
        books.setdefault(s.get("book_title") or s.get("book", "?"), []).append((start, s.get("page_end") or start))
    return [(title, _page_label(pages)) for title, pages in sorted(books.items())]


def _call_label(event: dict) -> str:
    def fmt(v):
        if isinstance(v, str):  # readable quoting: no backslash escapes
            return f"'{v}'" if '"' in v else f'"{v}"'
        return json.dumps(v, ensure_ascii=False)

    args = ", ".join(f"{k}={fmt(v)}" for k, v in (event.get("input") or {}).items())
    return f"{event['name']}({args})".replace("`", "'")


def answer_markdown(run: dict) -> str:
    """Markdown document for one run. Raises ValueError if it has no finished answer."""
    end = _run_end(run)
    if end is None or not (end.get("answer") or "").strip() or end.get("stop_reason") == "error":
        raise ValueError("this question has no finished answer to export")

    calls = [e for e in run.get("events", []) if e.get("type") == "tool_call"]
    usage = end.get("usage") or {}
    asked = datetime.fromtimestamp(run.get("asked_at") or time.time()).strftime("%Y-%m-%d %H:%M")
    meta = [asked, end.get("model"), f"{len(calls)} searches" if calls else None,
            f"${usage['cost_usd']:.3f}" if usage.get("cost_usd") is not None else None]

    lines = [f"# {run['question'].strip()}", "", "*" + " · ".join(m for m in meta if m) + "*", "",
             end["answer"].strip(), ""]

    sources = _sources_by_book(end.get("sources") or [])
    if sources:
        lines += ["---", "", "## Sources", ""]
        lines += [f"- *{title}*, {pages}" for title, pages in sources]
        lines.append("")
    web = list({s["url"]: s for s in end.get("sources") or [] if s.get("url")}.values())
    if web:
        lines += ["## Web sources", ""]
        lines += [f"- [{s.get('book_title') or s['url']}]({s['url']})" for s in web]
        lines.append("")
    research = end.get("research")
    if research:
        lines += _research_section(research)
    if calls:
        lines += ["## Research steps", ""]
        for i, c in enumerate(calls, 1):
            who = f"{c['scope']['agent']} ({c['scope']['task']}): " if c.get("scope") else ""
            lines.append(f"{i}. {who}`{_call_label(c)}`")
        lines.append("")
    lines.append("*Exported from Library RAG.*")
    return "\n".join(lines) + "\n"


def _research_section(r: dict) -> list[str]:
    """Research mode: the plan, each sub-question's outcome, and the critic's scores per round."""
    reason = {"accepted": "the reviewer accepted the answer", "max_rounds": "the round limit was reached",
              "budget": "the budget was reached", "stalled": "the team could not continue"}.get(r.get("reason"), r.get("reason"))
    lines = ["## Research process", "", f"*{r.get('rounds', 0)} round(s); stopped because {reason}.*", ""]
    if r.get("approach"):
        lines += [f"**Plan:** {r['approach']}", ""]
    if r.get("sub_questions"):
        lines += ["| # | Round | Specialist | Sub-question | Outcome |", "|---|---|---|---|---|"]
        for q in r["sub_questions"]:
            outcome = f"{q.get('confidence')} confidence" if q.get("status") == "reported" else q.get("status")
            lines.append(f"| {q['id']} | {q['round']} | {q['specialist']} | {q['question'].replace('|', '/')} | {outcome} |")
        lines.append("")
    for rv in r.get("reviews", []):
        scores = ", ".join(f"{k} {v}" for k, v in (rv.get("scores") or {}).items())
        lines += [f"**Review, round {rv['round']}: {rv.get('verdict')}** ({scores}; pass mark {rv.get('threshold')})", ""]
        if rv.get("summary"):
            lines += [rv["summary"], ""]
        lines += [f"- {i}" for i in rv.get("issues") or []]
        lines.append("")
    return lines


def markdown_to_pdf(md_text: str, title: str = "Library RAG answer") -> bytes:
    """Render Markdown to an A4 PDF with PyMuPDF's HTML layout engine."""
    html = markdown_lib.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    story = pymupdf.Story(html=html, user_css=PDF_CSS)
    page = pymupdf.paper_rect("a4")
    body = page + (54, 54, -54, -60)  # margins: 0.75in, a bit more at the bottom for page numbers

    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    more = True
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(body)
        story.draw(device)
        writer.end_page()
    writer.close()

    doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
    for i, p in enumerate(doc, 1):
        p.insert_text((page.width - 54 - 60, page.height - 32), f"{i} / {doc.page_count}", fontsize=8, color=(0.45, 0.5, 0.48))
    doc.set_metadata({"title": title, "creator": "Library RAG"})
    return doc.tobytes(garbage=3, deflate=True)
