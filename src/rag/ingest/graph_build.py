"""Build a concept graph from the books' indexes and outlines.

Nodes
  * concept: an index term, merged across books ("bounded context" in five
    books is one node). Acronyms and "see" references become aliases.
  * person:  index entries shaped like "Fowler, Martin".
  (Sections are attached to concepts as evidence, not as separate nodes.)

Edges
  * SUBTOPIC: "data mesh > data products", when the sub-entry is itself a
    concept somewhere in the corpus.
  * SEE_ALSO: the indexer's own cross-references.
  * RELATED: co-occurrence. Two concepts that are indexed to the same book
    sections, across many sections, are related. Score is a cosine over
    section-occurrence sets:  shared / sqrt(n_a * n_b).

Everything is derived from metadata the publishers already curated, so the
graph costs nothing to build and every edge can be traced back to pages.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from rag.ingest.extract import Book
from rag.ingest.index_terms import IndexEntry
from rag.text import light_stem, norm_key

_PAREN = re.compile(r"\s*\(([^)]*)\)\s*")
_PERSON = re.compile(r"^[A-Z][\w'’-]+(?: [A-Z][\w'’-]+)?, [A-Z][\w.'’ -]+$")
_JUNK = re.compile(r"^(and|or|of|for|with|in|on|to|the|as|vs\.?|versus)\b", re.I)


GENERIC_SUBTOPICS = frozenset(
    concept_key_raw
    for concept_key_raw in """definition defined overview example examples benefit benefits challenge challenges
    style styles type types use case use cases advantage advantages disadvantage disadvantages trade off trade offs
    tradeoff tradeoffs pattern patterns principle principles approach approaches implementation implementing
    history origin origins introduction role roles purpose importance characteristic characteristics problem
    problems solution solutions description issue issues limitation limitations model models strategy strategies
    process tool tools practice practices component components team teams data system systems service services
    design architecture testing test security performance cost costs risk risks value values goal goals""".split()
)


def concept_key(text: str) -> str:
    return " ".join(light_stem(t) for t in norm_key(text).split())


@dataclass
class Concept:
    key: str
    names: Counter = field(default_factory=Counter)
    kind: str = "concept"
    aliases: set[str] = field(default_factory=set)
    # slug -> {"pages": set, "aspects": {aspect: set(pages)}}
    books: dict[str, dict] = field(default_factory=dict)
    sections: set[str] = field(default_factory=set)  # global section ids "slug#idx"

    @property
    def name(self) -> str:
        return self.names.most_common(1)[0][0]


def _canonical(term: str) -> tuple[str, list[str], str | None]:
    """'EDA (event-driven architecture)' -> ('event-driven architecture', ['EDA'], None)
    'stability, as implicit characteristic' -> ('stability', [], 'as implicit characteristic')"""
    aliases: list[str] = []
    m = _PAREN.search(term)
    if m:
        inside, outside = m.group(1).strip(), _PAREN.sub(" ", term).strip()
        if len(inside.split()) > len(outside.split()) and len(outside) <= 10:
            term, aliases = inside, [outside]  # outside was the acronym
        else:
            term = outside
            if re.fullmatch(r"[A-Z][A-Za-z0-9/&-]{1,9}", inside):
                aliases = [inside]
    qualifier = None
    if not _PERSON.match(term) and ", " in term:
        head, tail = term.split(", ", 1)
        if tail[:1].islower() and len(head) > 2:
            term, qualifier = head, tail
    return term.strip(), aliases, qualifier


def _page_sections(book: Book) -> dict[int, set[int]]:
    """PDF page -> section indices whose span covers that page."""
    out: dict[int, set[int]] = defaultdict(set)
    ordered = sorted(book.sections, key=lambda s: (s.page, s.idx))
    for i, s in enumerate(ordered):
        unit = book.units[s.unit]
        end = unit.end_page
        for nxt in ordered[i + 1 :]:
            if nxt.page > s.page:
                if nxt.unit == s.unit:
                    end = min(end, nxt.page)
                break
        for p in range(s.page, max(s.page, end) + 1):
            out[p].add(s.idx)
    # Prefer the most specific sections: drop a section from a page when a
    # deeper section of the same unit also covers it.
    for p, idxs in out.items():
        deepest = max(book.sections[i].level for i in idxs)
        out[p] = {i for i in idxs if book.sections[i].level >= deepest}
    return out


def build_graph(books: list[Book], entries: dict[str, list[IndexEntry]], max_related: int = 24) -> dict:
    concepts: dict[str, Concept] = {}
    alias_to_key: dict[str, str] = {}
    see_also_raw: list[tuple[str, str]] = []
    subtopic_raw: list[tuple[str, str]] = []
    see_raw: list[tuple[str, str]] = []

    section_table: dict[str, list] = {}
    for book in books:
        for s in book.sections:
            u = book.units[s.unit]
            section_table[f"{book.slug}#{s.idx}"] = [book.slug, u.title, " > ".join(s.path), s.page, u.file]

    for book in books:
        page_secs = _page_sections(book)
        for e in entries.get(book.slug, []):
            top = e.parents[0] if e.parents else e.term
            name, aliases, qualifier = _canonical(top)
            key = concept_key(name)
            if len(key) < 3 or key.isdigit() or _JUNK.match(name):
                continue
            c = concepts.get(key)
            if c is None:
                c = concepts[key] = Concept(key)
                if _PERSON.match(name):
                    c.kind = "person"
            if not e.parents:
                c.names[name] += 1
            for a in aliases:
                c.aliases.add(a)
                alias_to_key.setdefault(concept_key(a), key)

            entry_b = c.books.setdefault(book.slug, {"pages": set(), "aspects": {}})
            entry_b["pages"].update(e.pages)
            aspect_parts = [p for p in [qualifier, *e.parents[1:], e.term if e.parents else None] if p]
            if aspect_parts and e.pages:
                entry_b["aspects"].setdefault(" > ".join(aspect_parts), set()).update(e.pages)
            for p in e.pages:
                c.sections.update(f"{book.slug}#{i}" for i in page_secs.get(p, ()))

            if e.parents:
                sub_name, _, _ = _canonical(e.term)
                subtopic_raw.append((key, concept_key(sub_name)))
            for t in e.see:
                (see_raw if not e.pages else see_also_raw).append((key, concept_key(_canonical(t)[0])))
            for t in e.see_also:
                see_also_raw.append((key, concept_key(_canonical(t)[0])))

    # Concepts with no pages anywhere are pure "see" stubs -> aliases.
    for src, dst in see_raw:
        if dst in concepts and src in concepts and not any(b["pages"] for b in concepts[src].books.values()):
            concepts[dst].aliases.add(concepts[src].name if concepts[src].names else src)
            alias_to_key[src] = dst
    # Merge alias nodes ("ddd") into their canonical concept ("domain-driven design").
    for k in list(concepts):
        dst = alias_to_key.get(k)
        while dst in alias_to_key and alias_to_key[dst] != dst and dst != k:
            dst = alias_to_key[dst]
        if not dst or dst == k or dst not in concepts:
            continue
        src, tgt = concepts.pop(k), concepts[dst]
        tgt.aliases.update(src.names or [k])
        tgt.aliases.update(src.aliases)
        tgt.sections |= src.sections
        for slug, v in src.books.items():
            b = tgt.books.setdefault(slug, {"pages": set(), "aspects": {}})
            b["pages"] |= v["pages"]
            for a, pages in v["aspects"].items():
                b["aspects"].setdefault(a, set()).update(pages)
    for k in [k for k, c in concepts.items() if not c.names]:
        # only ever seen as a parent of nothing / qualifier: give it a name
        concepts[k].names[k] += 1

    edges: dict[str, dict[str, dict]] = defaultdict(dict)

    def add_edge(a: str, b: str, kind: str, weight: float, shared: int = 0) -> None:
        a, b = alias_to_key.get(a, a), alias_to_key.get(b, b)
        if a == b or a not in concepts or b not in concepts:
            return
        for x, y in ((a, b), (b, a)):
            cur = edges[x].get(y)
            if cur is None or (kind != "related" and cur["type"] == "related"):
                edges[x][y] = {"type": kind, "weight": round(weight, 4), "shared": shared}

    for a, b in subtopic_raw:
        b = alias_to_key.get(b, b)
        # Only link sub-entries that are real concepts in their own right
        # (seen as a top-level entry somewhere), not "definition" or "examples".
        if b in concepts and b not in GENERIC_SUBTOPICS and len(concepts[b].sections) >= 2:
            add_edge(a, b, "subtopic", 1.0)
    for a, b in see_also_raw:
        add_edge(a, b, "see_also", 1.0)

    # --- co-occurrence over sections --------------------------------------
    by_section: dict[str, list[str]] = defaultdict(list)
    for k, c in concepts.items():
        for s in c.sections:
            by_section[s].append(k)
    pair_counts: Counter[tuple[str, str]] = Counter()
    for keys in by_section.values():
        if len(keys) > 80:  # index-dense survey sections add noise, not signal
            keys = sorted(keys, key=lambda k: len(concepts[k].sections))[:80]
        keys = sorted(keys)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                pair_counts[(keys[i], keys[j])] += 1
    related: dict[str, list[tuple[float, int, str]]] = defaultdict(list)
    for (a, b), n in pair_counts.items():
        if n < 2:
            continue
        score = n / math.sqrt(len(concepts[a].sections) * len(concepts[b].sections))
        related[a].append((score, n, b))
        related[b].append((score, n, a))
    for a, lst in related.items():
        for score, n, b in sorted(lst, reverse=True)[:max_related]:
            add_edge(a, b, "related", score, n)

    return {
        "concepts": {
            k: {
                "name": c.name,
                "kind": c.kind,
                "aliases": sorted(c.aliases),
                "books": {
                    slug: {
                        "pages": sorted(v["pages"]),
                        "aspects": {a: sorted(p) for a, p in sorted(v["aspects"].items())},
                    }
                    for slug, v in c.books.items()
                    if v["pages"]
                },
                "sections": sorted(c.sections),
            }
            for k, c in concepts.items()
        },
        "aliases": alias_to_key,
        "edges": {a: [[b, e["type"], e["weight"], e["shared"]] for b, e in nbrs.items()] for a, nbrs in edges.items()},
        "sections": section_table,
    }
