import { marked } from "./vendor/marked.esm.js";
import DOMPurify from "./vendor/purify.es.mjs";

// ---------------------------------------------------------------------------
// Small DOM helpers
// ---------------------------------------------------------------------------
const $ = (sel, el = document) => el.querySelector(sel);

/** h("div", {class: "x", onclick: fn}, child, "text", ...) */
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const svgNS = "http://www.w3.org/2000/svg";
function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) el.setAttribute(k, v);
  for (const c of children) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return el;
}

const fmtMs = (ms) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);
const fmtNum = (n) => (n ?? 0).toLocaleString();
const fmtUsd = (x) => `$${(x ?? 0).toFixed(x < 0.01 ? 4 : 3)}`;
const esc = (t) => t.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const reEsc = (t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const json = (v) => JSON.stringify(v, null, 2);
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
};
/** A collapsible block of pretty-printed JSON or text. */
function rawBlock(summary, value, open = false) {
  const text = typeof value === "string" ? value : json(value);
  return h("details", { class: "raw-block", open }, h("summary", {}, summary), h("pre", { class: "raw" }, text));
}

const FAMILIES = {
  keyword: { label: "Keyword", desc: "BM25 over passages" },
  vector: { label: "Vector", desc: "cosine similarity" },
  hybrid: { label: "Hybrid", desc: "BM25 + vector, RRF" },
  graph: { label: "Graph", desc: "concept graph from indexes" },
  structure: { label: "Structure", desc: "library as a filesystem" },
  web: { label: "Web", desc: "DuckDuckGo + page reader, BM25" },
};

// ---------------------------------------------------------------------------
// App state
// ---------------------------------------------------------------------------
const state = { info: null, conversationId: null, busy: false, abort: null, bookBySlug: {}, bookByKey: [] };
const thread = $("#thread");
const scroller = $("#scroller");
const input = $("#input");
const sendBtn = $("#send");
const expandAll = $("#expand-all");

const normKey = (t) => t.toLowerCase().replace(/[’']/g, "").replace(/[^a-z0-9]+/g, " ").trim();

function bookSlugForTitle(title) {
  const k = normKey(title);
  const exact = state.bookByKey.find(([key]) => key === k);
  if (exact) return exact[1];
  const partial = state.bookByKey.find(([key]) => key.includes(k) || k.includes(key));
  return partial ? partial[1] : null;
}
const pdfHref = (slug, page) => `/pdf/${encodeURIComponent(slug)}#page=${page}`;

// ---------------------------------------------------------------------------
// Markdown with clickable citations
// ---------------------------------------------------------------------------
// "Book, p. 12" · "Book, pp. 12-14" · "Book, pp. 292-293, 302-303"
const CITE_PART = /^(.+?),\s*(pp?)\.\s*(\d+(?:\s*[-–]\s*\d+)?(?:\s*,\s*\d+(?:\s*[-–]\s*\d+)?)*)$/;

function linkCitations(md) {
  return md.replace(/\[([^\[\]\n]{3,300}?)\](?!\()/g, (whole, inner) => {
    const parts = inner.split(/\s*;\s*/);
    const links = [];
    for (const part of parts) {
      const m = part.match(CITE_PART);
      if (!m) return whole;
      const slug = bookSlugForTitle(m[1]);
      if (!slug) return whole;
      const pages = m[3].replace(/\s*[-–]\s*/g, "–").replace(/\s*,\s*/g, ", ");
      const firstPage = parseInt(m[3], 10);
      const title = state.bookBySlug[slug]?.title || m[1];
      const short = title.length > 26 ? title.slice(0, 24).trimEnd() + "…" : title;
      links.push(`<a class="cite" href="${pdfHref(slug, firstPage)}" target="_blank" rel="noopener" title="${esc(title)}, p. ${pages}">${esc(short)} · ${pages}</a>`);
    }
    return links.join("");
  });
}

function renderMarkdown(md) {
  const html = marked.parse(linkCitations(md || ""), { gfm: true, breaks: false });
  const clean = DOMPurify.sanitize(html, { ADD_ATTR: ["target"] });
  const tpl = document.createElement("template");
  tpl.innerHTML = clean;
  tpl.content.querySelectorAll('a[href^="http"]').forEach((a) => { a.target = "_blank"; a.rel = "noopener noreferrer"; a.classList.add("ext"); });
  return tpl.innerHTML;
}

// ---------------------------------------------------------------------------
// Tool result renderers (the "Results" tab)
// ---------------------------------------------------------------------------
function argsSummary(name, input) {
  const b = input.book ? ` · in ${input.book}` : "";
  switch (name) {
    case "keyword_search":
    case "semantic_search":
    case "hybrid_search":
      return `${/["“]/.test(input.query ?? "") ? input.query : `“${input.query ?? ""}”`}${b}`;
    case "explore_concept":
      return `${input.concept ?? ""}${b}`;
    case "find_connection":
      return `${input.from_concept} → ${input.to_concept}`;
    case "list_dir":
      return `/${input.path || ""}`;
    case "read_file":
      return `${input.path}${input.page ? ` @ page ${input.page}` : input.start_line ? `:${input.start_line}` : ""}`;
    case "grep":
      return `/${input.pattern}/ in /${input.path || ""}`;
    case "web_search":
      return `“${input.query ?? ""}”`;
    case "fetch_url":
      return `${input.url}${input.query ? ` · “${input.query}”` : ""}`;
    default:
      return JSON.stringify(input);
  }
}

function highlighter(terms) {
  const words = (terms || []).filter((t) => t.length > 1).map(reEsc);
  if (!words.length) return null;
  return new RegExp(`\\b(${words.join("|")})[a-z]*`, "gi");
}

function highlightInto(el, text, rx) {
  if (!rx) { el.textContent = text; return el; }
  let last = 0;
  for (const m of text.matchAll(rx)) {
    el.append(text.slice(last, m.index), h("mark", {}, m[0]));
    last = m.index + m[0].length;
  }
  el.append(text.slice(last));
  return el;
}

function hitItem(hit, { scoreLabel, barPct, extra, rx }) {
  const pages = hit.page_start === hit.page_end ? `p. ${hit.page_start}` : `pp. ${hit.page_start}–${hit.page_end}`;
  const snippet = highlightInto(h("p", { class: "snippet clamped" }), hit.text, rx);
  const more = h("button", { class: "linkish", type: "button", onclick: () => {
    const clamped = snippet.classList.toggle("clamped");
    more.textContent = clamped ? "Show full passage" : "Show less";
  } }, "Show full passage");
  return h("li", { class: "hit" },
    h("div", { class: "hit-rank" }, `#${hit.rank}`),
    h("div", {},
      h("div", { class: "hit-head" },
        h("span", { class: "hit-book" }, hit.book_title),
        h("a", { class: "hit-pages", href: pdfHref(hit.book, hit.page_start), target: "_blank", rel: "noopener", title: "Open the PDF at this page" }, `${pages} ↗`)),
      h("div", { class: "hit-path" }, hit.section_path.join(" › ")),
      h("div", { class: "score" }, h("span", { class: "bar" }, h("i", { style: `width:${Math.max(3, Math.min(100, barPct))}%` })), scoreLabel, extra),
      snippet, more));
}

const R = {};

R.keyword_search = (d) => {
  const st = d.stats;
  const rx = highlighter(st.query_terms);
  const max = Math.max(...d.hits.map((x) => x.score), 1e-9);
  return h("div", {},
    h("div", { class: "kv" },
      h("span", {}, "terms (IDF) ", h("span", { class: "chips" }, st.query_terms.map((t) => h("span", { class: "chip fam" }, `${t} ${st.idf[t] ?? "—"}`)))),
      st.phrases.length ? h("span", {}, "phrases ", h("b", {}, st.phrases.map((p) => `“${p}”`).join(", "))) : null,
      h("span", {}, "matching chunks ", h("b", {}, fmtNum(st.matching_chunks))),
      st.unknown_terms.length ? h("span", {}, "not in vocabulary ", h("b", {}, st.unknown_terms.join(", "))) : null),
    h("ul", { class: "hits" }, d.hits.map((x) => hitItem(x, {
      rx, barPct: (x.score / max) * 100, scoreLabel: `BM25 ${x.score.toFixed(2)}`,
      extra: h("span", { class: "chips" }, Object.entries(x.term_scores || {}).map(([t, v]) => h("span", { class: "chip", title: "this term's BM25 contribution" }, `${t} +${v}`))),
    })))
  );
};

R.semantic_search = (d) => {
  const st = d.stats;
  const dist = st.similarity_distribution;
  const lo = dist.median, hi = Math.max(dist.max, lo + 1e-6);
  return h("div", {},
    h("div", { class: "kv" },
      h("span", {}, "model ", h("b", {}, st.model)),
      h("span", {}, "dims ", h("b", {}, st.dimensions)),
      h("span", {}, "vectors scanned ", h("b", {}, fmtNum(st.vectors_scanned))),
      h("span", {}, "query tokens ", h("b", {}, st.query_tokens)),
      h("span", {}, "cosine max/p99/median ", h("b", {}, `${dist.max} / ${dist.p99} / ${dist.median}`)),
      h("span", { title: "first 8 of the query embedding's dimensions" }, "q[0:8] ", h("b", { class: "mono" }, `[${st.query_vector_head.join(", ")}]`))),
    h("ul", { class: "hits" }, d.hits.map((x) => hitItem(x, {
      barPct: ((x.score - lo) / (hi - lo)) * 100, scoreLabel: `cosine ${x.score.toFixed(4)}`,
    })))
  );
};

R.hybrid_search = (d) => {
  const st = d.stats;
  const rx = highlighter(st.bm25?.query_terms);
  const max = Math.max(...d.hits.map((x) => x.score), 1e-9);
  return h("div", {},
    h("div", { class: "kv" },
      h("span", {}, "fusion ", h("b", {}, `RRF, k=${st.rrf_k}`)),
      h("span", {}, "candidates per ranker ", h("b", {}, st.candidate_pool)),
      h("span", {}, "BM25 matches ", h("b", {}, fmtNum(st.bm25?.matching_chunks))),
      st.vector ? h("span", {}, "vector model ", h("b", {}, st.vector.model)) : h("span", {}, h("b", {}, "vector index unavailable"))),
    h("ul", { class: "hits" }, d.hits.map((x) => hitItem(x, {
      rx, barPct: (x.score / max) * 100, scoreLabel: `RRF ${x.score.toFixed(4)}`,
      extra: h("span", { class: "chips" },
        h("span", { class: "chip", title: x.bm25_score != null ? `BM25 ${x.bm25_score}` : "not in BM25 top" }, `bm25 ${x.ranks.bm25 ? "#" + x.ranks.bm25 : "–"}`),
        h("span", { class: "chip", title: x.cosine != null ? `cosine ${x.cosine}` : "not in vector top" }, `vector ${x.ranks.vector ? "#" + x.ranks.vector : "–"}`)),
    })))
  );
};

function graphSvg(d) {
  // One elliptical ring; labels sit outside their node, anchored away from the centre.
  const W = 460, H = 330, cx = W / 2, cy = H / 2, rx = 108, ry = 118;
  const nb = [
    ...d.neighbors.subtopic.slice(0, 5).map((n) => ({ ...n, kind: "subtopic" })),
    ...d.neighbors.see_also.slice(0, 3).map((n) => ({ ...n, kind: "see_also" })),
    ...d.neighbors.related.slice(0, 8).map((n) => ({ ...n, kind: "related" })),
  ];
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "graph-svg", role: "img", "aria-label": `Concept graph around ${d.concept.name}` });
  const color = { subtopic: "var(--f-structure)", see_also: "var(--f-vector)", related: "var(--f-graph)" };
  const maxW = Math.max(...nb.filter((n) => n.kind === "related").map((n) => n.weight), 0.01);
  nb.forEach((n, i) => {
    const a = (i / nb.length) * Math.PI * 2 - Math.PI / 2;
    n.cos = Math.cos(a); n.sin = Math.sin(a);
    n.x = cx + n.cos * rx; n.y = cy + n.sin * ry;
    const op = n.kind === "related" ? 0.25 + 0.75 * (n.weight / maxW) : 0.8;
    svg.append(s("line", { x1: cx, y1: cy, x2: n.x, y2: n.y, stroke: color[n.kind], "stroke-width": 1.5, "stroke-opacity": op, "stroke-dasharray": n.kind === "see_also" ? "4 3" : null }));
  });
  for (const n of nb) {
    const label = n.name.length > 20 ? n.name.slice(0, 19) + "…" : n.name;
    const anchor = n.cos > 0.12 ? "start" : n.cos < -0.12 ? "end" : "middle";
    const lx = n.x + n.cos * 9;
    const ly = n.y + (anchor === "middle" ? (n.sin > 0 ? 16 : -9) : 3.5);
    const g = s("g", { style: "cursor:pointer" },
      s("title", {}, `${n.name} (${n.kind.replace("_", " ")}${n.kind === "related" ? `, ${n.shared_sections} shared sections, weight ${n.weight}` : ""}). Click to ask about it.`),
      s("circle", { cx: n.x, cy: n.y, r: 3.5 + Math.min(n.books, 10) * 0.45, fill: color[n.kind] }),
      s("text", { x: lx, y: ly, "text-anchor": anchor, "font-size": 10 }, label));
    g.addEventListener("click", () => { input.value = `What do the books say about ${n.name}?`; input.focus(); autosize(); });
    svg.append(g);
  }
  svg.append(s("circle", { cx, cy, r: 12, fill: "var(--accent)" }));
  const title = d.concept.name.length > 28 ? d.concept.name.slice(0, 27) + "…" : d.concept.name;
  svg.append(s("text", { x: cx, y: cy + 4, "text-anchor": "middle", "font-size": 12.5, "font-weight": 700, "paint-order": "stroke", stroke: "var(--surface-2)", "stroke-width": 4, dy: 20 }, title));
  return svg;
}

R.explore_concept = (d) => {
  if (!d.found) return h("div", { class: "error-box" }, `No concept matches “${d.query}”.`);
  const max = Math.max(...d.coverage.map((c) => c.n_pages), 1);
  return h("div", {},
    h("div", { class: "kv" },
      h("span", {}, "concept ", h("b", {}, d.concept.name)),
      d.concept.aliases.length ? h("span", {}, "aliases ", h("b", {}, d.concept.aliases.slice(0, 5).join(", "))) : null,
      h("span", {}, "books ", h("b", {}, d.n_books)),
      h("span", {}, "sections ", h("b", {}, d.n_sections)),
      d.other_matches.length ? h("span", {}, "also matched ", h("b", {}, d.other_matches.map((m) => m.name).join(", "))) : null),
    h("div", { class: "graph-wrap" },
      graphSvg(d),
      h("div", {},
        h("div", { class: "side-label" }, "Coverage by book (indexed pages)"),
        h("ul", { class: "coverage" }, d.coverage.slice(0, 12).map((c) => h("li", {},
          h("div", { class: "row" },
            h("a", { href: pdfHref(c.book, c.pages[0] || 1), target: "_blank", rel: "noopener" }, c.title),
            h("span", { class: "bar" }, h("i", { style: `width:${(c.n_pages / max) * 100}%` })),
            h("span", { class: "n" }, `${c.n_pages} pp`),
            c.sections.length ? h("span", { class: "sub" }, c.sections.slice(0, 2).map((x) => `§ ${x.path.split(" > ").slice(-1)[0]} (p. ${x.page})`).join(" · ")) : null))))),
    ),
    h("div", { class: "kv", style: "margin-top:12px" },
      h("span", {}, h("b", { style: "color:var(--f-structure)" }, "—"), " sub-topic"),
      h("span", {}, h("b", { style: "color:var(--f-vector)" }, "- -"), " see also"),
      h("span", {}, h("b", { style: "color:var(--f-graph)" }, "—"), " co-occurs in the same sections (opacity = strength)"))
  );
};

R.find_connection = (d) => {
  if (!d.found) return h("div", { class: "error-box" }, `No path found${d.from ? ` between ${d.from} and ${d.to}` : ""}.`);
  const chain = [h("span", { class: "node-chip" }, d.hops[0]?.from ?? d.from)];
  for (const hop of d.hops) chain.push(h("span", { class: "edge-label" }, `— ${hop.edge.replace("_", " ")} →`), h("span", { class: "node-chip" }, hop.to));
  return h("div", {},
    h("div", { class: "path-chain" }, chain),
    h("ul", { class: "coverage" }, d.hops.map((hop) => h("li", {},
      h("div", {}, h("b", {}, `${hop.from} → ${hop.to}`), h("span", { class: "edge-label" }, `  ${hop.edge}, weight ${hop.weight}`)),
      hop.evidence.map((e) => h("div", { class: "hit-path" }, `${e.book} › ${e.path} (p. ${e.page})`))))));
};

R.list_dir = (d) => h("ul", { class: "tree" }, d.entries.map((e) => h("li", {},
  h("span", {}, e.type === "dir" ? `📁 ${e.name}` : `📄 ${e.name}`),
  h("span", { class: "meta" }, e.type === "dir" ? `${e.files} files` : `${e.title ?? ""}${e.pages ? ` · pp. ${e.pages}` : ""} · ${e.lines} lines`))));

R.read_file = (d) => h("div", {},
  h("div", { class: "kv" }, h("span", {}, "file ", h("b", { class: "mono" }, d.path)), h("span", {}, "lines ", h("b", {}, `${d.start_line}–${d.end_line} of ${d.total_lines}`))),
  h("div", { class: "code" }, d.lines.map((line, i) => h("div", { class: `ln${line.startsWith("#") ? " h" : ""}${line.startsWith("[page ") ? " pg" : ""}` },
    h("span", {}, d.start_line + i), h("span", {}, line)))));

R.grep = (d) => {
  let rx = null;
  try { rx = new RegExp(d.pattern, "gi"); } catch { /* invalid regex shows plain text */ }
  return h("div", {},
    h("div", { class: "kv" }, h("span", {}, "matches ", h("b", {}, fmtNum(d.total_matches))), h("span", {}, "files ", h("b", {}, `${d.files_matched} / ${d.files_searched}`))),
    h("ul", { class: "hits" }, d.matches.map((m) => h("li", { class: "hit" },
      h("div", { class: "hit-rank" }, ""),
      h("div", {},
        h("div", { class: "hit-path mono" }, `${m.file}:${m.line}${m.page ? ` · p. ${m.page}` : ""}`),
        highlightInto(h("p", { class: "snippet" }), m.text, rx))))));
};

const hostOf = (url) => { try { return new URL(url).hostname.replace(/^www\./, ""); } catch { return url; } };

R.web_search = (d) => h("div", {},
  h("div", { class: "kv" },
    h("span", {}, "engine ", h("b", {}, "DuckDuckGo")),
    h("span", {}, "results ", h("b", {}, d.results.length)),
    h("span", {}, "pages read ", h("b", {}, d.results.filter((r) => r.fetched).length)),
    h("span", {}, "passage ranking ", h("b", {}, "BM25"))),
  h("ul", { class: "hits" }, d.results.map((r) => h("li", { class: "hit" },
    h("div", { class: "hit-rank" }, `#${r.rank}`),
    h("div", {},
      h("div", { class: "hit-head" },
        h("a", { class: "hit-book", href: r.url, target: "_blank", rel: "noopener noreferrer" }, r.title),
        h("span", { class: "hit-pages" }, hostOf(r.url))),
      r.snippet ? h("div", { class: "hit-path" }, r.snippet) : null,
      r.error ? h("div", { class: "error-box" }, `Not read: ${r.error}`) : null,
      (r.passages || []).map((p) => h("div", {},
        h("div", { class: "score" }, h("span", { class: "chip fam" }, `BM25 ${p.score}`)),
        h("p", { class: "snippet" }, p.text))))))));

R.fetch_url = (d) => h("div", {},
  h("div", { class: "kv" },
    h("span", {}, "page ", h("a", { href: d.url, target: "_blank", rel: "noopener noreferrer" }, d.title || hostOf(d.url))),
    h("span", {}, "paragraphs ", h("b", {}, d.paragraphs)),
    d.query ? h("span", {}, "ranked for ", h("b", {}, `“${d.query}”`)) : h("span", {}, h("b", {}, "first passages"))),
  h("ul", { class: "hits" }, d.passages.map((p, i) => h("li", { class: "hit" },
    h("div", { class: "hit-rank" }, `#${i + 1}`),
    h("div", {}, d.query ? h("div", { class: "score" }, h("span", { class: "chip fam" }, `BM25 ${p.score}`)) : null, h("p", { class: "snippet" }, p.text))))));

// ---------------------------------------------------------------------------
// A Turn: one question, its trace of steps, and the answer
// ---------------------------------------------------------------------------
class Turn {
  constructor(question, { live = true, convId = null, runIndex = null } = {}) {
    this.live = live;
    this.convId = convId;
    this.runIndex = runIndex;
    this.llm = {};
    this.tools = {};
    this.families = [];
    this.text = {};       // iteration -> streamed text
    this.lastIteration = 0;
    this.started = performance.now();
    this.cost = 0;
    this.timeline = { llm: {}, tools: {}, inputStart: {} };

    this.summaryLabel = h("span", { class: "label" }, live ? "Working…" : "Steps");
    this.familyBar = h("span", { class: "family-bar", "aria-hidden": "true" });
    this.summaryMeta = h("span", { class: "meta" });
    this.steps = h("ol", { class: "steps" });
    this.timelineEl = h("div", { class: "dbg timeline" });
    this.trace = h("details", { class: "trace", open: true },
      h("summary", {}, h("span", { class: "chev" }, "▸"), this.summaryLabel, this.familyBar, this.summaryMeta),
      h("div", { class: "trace-body" }, this.steps, this.timelineEl));
    this.answerBody = h("div", { class: "md" });
    this.answerFoot = h("div", { class: "answer-foot", hidden: true });
    this.answer = h("section", { class: "answer", "aria-live": "polite" }, this.answerBody, this.answerFoot);
    this.answer.hidden = true;
    this.el = h("article", { class: "turn" }, h("div", { class: "question" }, question), this.trace, this.answer);
    thread.append(this.el);
    this.renderPending = false;
  }

  updateSummary(extra = {}) {
    const n = Object.keys(this.llm).length, t = Object.keys(this.tools).length;
    const parts = [`${n} LLM call${n === 1 ? "" : "s"}`, `${t} tool call${t === 1 ? "" : "s"}`];
    if (extra.duration_ms != null) parts.push(fmtMs(extra.duration_ms));
    if (this.cost) parts.push(fmtUsd(this.cost));
    this.summaryMeta.textContent = parts.join(" · ");
  }

  addStep(cls, content) {
    const li = h("li", { class: `step ${cls}` }, h("span", { class: "step-dot" }), content);
    this.steps.append(li);
    return li;
  }

  handle(ev) {
    switch (ev.type) {
      case "llm_start": {
        const head = h("div", { class: "llm-head" }, h("b", {}, `Claude · call ${ev.iteration}`), h("span", {}, `${ev.n_messages} messages in context`), h("span", { class: "meta" }));
        const thinking = h("div", { class: "thinking" });
        const narration = h("div", { class: "narration" });
        const dbg = h("div", { class: "dbg llm-debug" });
        const li = this.addStep("fam-llm running", h("div", {}, head, thinking, narration, dbg));
        this.llm[ev.iteration] = { li, head, thinking, narration, dbg };
        this.timeline.llm[ev.iteration] = { start: ev.t };
        this.lastIteration = ev.iteration;
        this.text[ev.iteration] = "";
        break;
      }
      case "llm_request": {
        const s = this.llm[ev.iteration];
        if (s) s.dbg.prepend(this.requestView(ev));
        break;
      }
      case "thinking_delta": {
        const s = this.llm[ev.iteration];
        if (s) s.thinking.textContent += ev.text;
        break;
      }
      case "text_delta": {
        this.text[ev.iteration] = (this.text[ev.iteration] || "") + ev.text;
        this.showAnswer(this.text[ev.iteration], true);
        break;
      }
      case "fallback": {
        this.addStep("fam-llm", h("div", { class: "llm-head" }, h("b", {}, "Fallback"), `${ev.from_model} declined; ${ev.to_model} continued`));
        break;
      }
      case "llm_end": {
        const s = this.llm[ev.iteration];
        if (!s) break;
        s.li.classList.remove("running");
        const u = ev.usage;
        this.cost += ev.cost_usd || 0;
        $(".meta", s.head).replaceChildren(
          h("span", { title: "uncached input tokens" }, `in ${fmtNum(u.input_tokens)}`),
          h("span", { title: "input tokens served from the prompt cache" }, `cached ${fmtNum(u.cache_read_input_tokens)}`),
          h("span", {}, `out ${fmtNum(u.output_tokens)}`),
          h("span", {}, fmtMs(ev.duration_ms)),
          h("span", {}, `stop: ${ev.stop_reason}`));
        if (!s.thinking.textContent.trim()) s.thinking.remove();
        Object.assign(this.timeline.llm[ev.iteration] || {}, { end: ev.t, ttft: ev.debug?.ttft_ms });
        if (ev.debug) s.dbg.append(this.responseView(ev));
        // Text in a turn that went on to call tools is narration, not the answer.
        if (ev.stop_reason === "tool_use" && this.text[ev.iteration]) {
          s.narration.textContent = this.text[ev.iteration];
          this.text[ev.iteration] = "";
          this.showAnswer("", false);
        }
        this.updateSummary();
        break;
      }
      case "tool_input_start": {
        // The model has started writing a tool call; the card appears on tool_call.
        this.timeline.inputStart[ev.id] = ev.t;
        break;
      }
      case "tool_call": {
        this.timeline.tools[ev.id] = { name: ev.name, family: ev.family, start: ev.t };
        this.addTool(ev);
        this.updateSummary();
        break;
      }
      case "tool_result": {
        if (this.timeline.tools[ev.id]) this.timeline.tools[ev.id].end = ev.t;
        this.finishTool(ev);
        break;
      }
      case "run_end": {
        this.finish(ev);
        break;
      }
      case "error": {
        this.addStep("fam-unknown", h("div", { class: "error-box" }, ev.message));
        break;
      }
    }
    if (this.live) maybeScroll();
  }

  addTool(ev) {
    const fam = ev.family in FAMILIES ? ev.family : "unknown";
    this.families.push(fam);
    this.familyBar.append(h("i", { style: `background:var(--f-${fam === "unknown" ? "llm" : fam})`, title: ev.name }));
    const status = h("span", { class: "tool-status" }, "running…");
    const body = h("div", { class: "tool-body" }, h("div", { class: "hit-path" }, "Waiting for results…"));
    const details = h("details", { class: "tool" },
      h("summary", {},
        h("span", { class: "tag" }, FAMILIES[fam]?.label ?? "Tool"),
        h("span", { class: "tool-name" }, ev.name),
        h("span", { class: "tool-args", title: argsSummary(ev.name, ev.input) }, argsSummary(ev.name, ev.input)),
        status),
      body);
    if (expandAll.checked) details.open = true;
    const li = this.addStep(`fam-${fam} running`, details);
    this.tools[ev.id] = { li, details, status, body, input: ev.input, name: ev.name };
  }

  finishTool(ev) {
    const t = this.tools[ev.id];
    if (!t) return;
    t.li.classList.remove("running");
    t.status.textContent = ev.error ? `failed · ${fmtMs(ev.duration_ms)}` : `✓ ${fmtMs(ev.duration_ms)}`;
    t.status.className = `tool-status ${ev.error ? "err" : "ok"}`;
    const panes = [];
    if (ev.error) {
      panes.push(["Error", h("div", { class: "error-box" }, ev.error)]);
    } else {
      let visual;
      try {
        visual = R[ev.name] ? R[ev.name](ev.data) : null;
      } catch (e) {
        console.error(e);
        visual = h("div", { class: "error-box" }, `Could not render: ${e.message}`);
      }
      if (visual) panes.push(["Results", visual]);
      panes.push(["What the model read", h("pre", { class: "raw" }, ev.text)]);
    }
    panes.push(["Input", h("pre", { class: "raw" }, JSON.stringify(t.input, null, 2))]);
    if (ev.lifecycle) panes.push(["Lifecycle", this.lifecycleView(ev, t), "dbg"]);
    t.body.replaceChildren(tabs(panes));
  }

  requestView(ev) {
    const parts = [h("div", { class: "kv" },
      h("span", {}, "model ", h("b", {}, ev.params?.model)),
      h("span", {}, "effort ", h("b", {}, ev.params?.output_config?.effort)),
      h("span", {}, "max_tokens ", h("b", {}, fmtNum(ev.params?.max_tokens))),
      ev.params?.tool_choice ? h("span", {}, "tool_choice ", h("b", {}, ev.params.tool_choice.type)) : null,
      h("span", {}, "messages ", h("b", {}, `${ev.total_messages} (${ev.new_messages.length} new)`)))];
    parts.push(rawBlock("Parameters", ev.params));
    if (ev.system) parts.push(rawBlock(`System prompt · ${fmtNum(ev.system.length)} chars`, ev.system));
    if (ev.tools) parts.push(rawBlock(`Tool schemas · ${ev.tools.length} tools`, ev.tools));
    const earlier = ev.earlier_messages ? `${ev.earlier_messages} earlier message(s) from previous questions, not repeated. ` : "";
    parts.push(rawBlock(`New messages in this request · ${earlier}${ev.new_messages.length} new`, ev.new_messages));
    return h("details", { class: "dbg-panel" }, h("summary", {}, "Request"), ...parts);
  }

  responseView(ev) {
    const d = ev.debug;
    const kv = h("div", { class: "kv" },
      h("span", {}, "request id ", h("b", { class: "mono" }, d.request_id || "–")),
      h("span", {}, "message id ", h("b", { class: "mono" }, d.message_id || "–")),
      h("span", { title: "time until the first generated token" }, "first token ", h("b", {}, d.ttft_ms != null ? fmtMs(d.ttft_ms) : "–")),
      h("span", {}, "total ", h("b", {}, fmtMs(ev.duration_ms))),
      h("span", {}, "stop ", h("b", {}, ev.stop_reason)),
      h("span", {}, "model ", h("b", {}, ev.model)));
    const parts = [kv];
    if (d.stop_details) parts.push(rawBlock("Stop details", d.stop_details, true));
    parts.push(rawBlock("Usage (raw)", d.usage_raw));
    parts.push(rawBlock(`Content blocks · ${d.content.map((b) => b.type).join(", ")}`, d.content));
    return h("details", { class: "dbg-panel" }, h("summary", {}, "Response"), ...parts);
  }

  lifecycleView(ev, t) {
    const started = this.timeline.inputStart[ev.id];
    const rows = [];
    if (started != null) rows.push(h("li", {}, h("span", { class: "lc-t" }, `${started} ms`), h("b", {}, "model started writing the call")));
    for (const st of ev.lifecycle) {
      const extra = [];
      if (st.changes) for (const [k, [a, b]] of Object.entries(st.changes)) extra.push(h("div", { class: "lc-detail" }, `${k}: ${JSON.stringify(a)} → ${JSON.stringify(b)}`));
      if (st.output_chars != null) extra.push(h("div", { class: "lc-detail" }, `${fmtNum(st.output_chars)} chars (~${fmtNum(st.approx_tokens)} tokens) returned to the model · ${st.sources} sources`));
      if (st.error) extra.push(h("div", { class: "lc-detail err" }, st.error));
      if (st.traceback) extra.push(h("pre", { class: "raw" }, st.traceback));
      rows.push(h("li", {}, h("span", { class: "lc-t" }, `${st.t} ms`), h("b", {}, st.stage.replace("_", " ")), ...extra));
    }
    return h("div", {},
      h("ol", { class: "lifecycle" }, rows),
      h("div", { class: "two-col" },
        rawBlock("Input as the model sent it", ev.raw_input ?? {}, true),
        rawBlock("Input the tool ran with", t.input, true)));
  }

  waterfall(totalMs) {
    const rows = [];
    for (const [it, c] of Object.entries(this.timeline.llm)) if (c.end != null) rows.push({ label: `Claude call ${it}`, start: c.start, end: c.end, ttft: c.ttft, cls: "wf-llm" });
    for (const tl of Object.values(this.timeline.tools)) if (tl.end != null) rows.push({ label: tl.name, start: tl.start, end: tl.end, cls: `wf-tool fam-${tl.family in FAMILIES ? tl.family : "unknown"}` });
    if (!rows.length) return h("div");
    rows.sort((a, b) => a.start - b.start);
    const total = Math.max(totalMs || 0, ...rows.map((r) => r.end), 1);
    const pct = (ms) => `${(100 * ms / total).toFixed(2)}%`;
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => h("span", { style: `left:${f * 100}%` }, fmtMs(Math.round(f * total))));
    return h("div", {},
      h("div", { class: "side-label" }, "Timeline"),
      h("div", { class: "wf" },
        h("div", { class: "wf-row wf-axis" }, h("span"), h("div", { class: "wf-track" }, ticks)),
        rows.map((r) => {
          const dur = r.end - r.start;
          const bar = h("span", { class: `wf-bar ${r.cls}`, style: `left:${pct(r.start)};width:${pct(Math.max(dur, total / 300))}`,
            title: `${r.label}: ${fmtMs(dur)}${r.ttft != null ? ` (first token after ${fmtMs(r.ttft)})` : ""}` },
            r.ttft != null ? h("i", { class: "wf-wait", style: `width:${Math.min(100, 100 * r.ttft / Math.max(dur, 1)).toFixed(1)}%` }) : null);
          return h("div", { class: "wf-row" }, h("span", { class: "wf-label", title: r.label }, r.label), h("div", { class: "wf-track" }, bar), h("span", { class: "wf-dur" }, fmtMs(dur)));
        })),
      h("div", { class: "wf-legend" }, h("span", {}, h("i", { class: "wf-wait-swatch" }), "waiting for first token"), h("span", {}, h("i", { class: "wf-gen-swatch" }), "generating / running")));
  }

  showAnswer(md, streaming) {
    this.answer.hidden = !md;
    this.pendingMd = md;
    this.pendingStreaming = streaming;
    if (this.renderPending) return;
    this.renderPending = true;
    requestAnimationFrame(() => {
      this.renderPending = false;
      this.answerBody.innerHTML = renderMarkdown(this.pendingMd);
      this.answerBody.classList.toggle("cursor", !!this.pendingStreaming);
    });
  }

  finish(ev) {
    this.summaryLabel.textContent = ev.stop_reason === "error" ? "Stopped with an error" : "Steps";
    this.timelineEl.replaceChildren(this.waterfall(ev.duration_ms));
    for (const s of Object.values(this.llm)) s.li.classList.remove("running");
    if (ev.usage) this.cost = ev.usage.cost_usd;
    this.updateSummary({ duration_ms: ev.duration_ms });
    this.showAnswer(ev.answer || "", false);

    const foot = [];
    const sources = (ev.sources || []).filter((x) => x.page_start || x.url);
    if (sources.length) {
      const items = sources.slice(0, 60).map((x) => x.url ? h("li", {},
        h("a", { href: x.url, target: "_blank", rel: "noopener noreferrer" }, x.book_title || hostOf(x.url)), ` — web, ${hostOf(x.url)}`,
        h("span", { class: "edge-label" }, `  via ${x.via.join(", ")}`)) : h("li", {},
        h("a", { href: pdfHref(x.book, x.page_start), target: "_blank", rel: "noopener" }, `${x.book_title}, p. ${x.page_start}`),
        x.section ? ` — ${x.section.split(" > ").slice(-1)[0]}` : "",
        h("span", { class: "edge-label" }, `  via ${x.via.join(", ")}`)));
      foot.push(h("details", { class: "sources" }, h("summary", {}, `${sources.length} passages consulted`), h("ul", {}, items)));
    }
    if (ev.usage) {
      const u = ev.usage;
      foot.push(h("div", { class: "usage" },
        h("span", {}, h("b", {}, ev.model)),
        h("span", {}, "input ", h("b", {}, fmtNum(u.input_tokens))),
        h("span", {}, "cache read ", h("b", {}, fmtNum(u.cache_read_input_tokens))),
        h("span", {}, "cache write ", h("b", {}, fmtNum(u.cache_creation_input_tokens))),
        h("span", {}, "output ", h("b", {}, fmtNum(u.output_tokens))),
        h("span", {}, "cost ", h("b", {}, fmtUsd(u.cost_usd))),
        h("span", {}, "time ", h("b", {}, fmtMs(ev.duration_ms)))));
    }
    const exportable = ev.answer && ev.stop_reason !== "error" && this.convId != null && this.runIndex != null;
    if (exportable) {
      const base = `/api/conversations/${encodeURIComponent(this.convId)}/runs/${this.runIndex}/export`;
      foot.push(h("div", { class: "export" },
        h("span", {}, "Export"),
        h("a", { class: "btn btn-sm", href: `${base}?format=md`, download: "" }, "Markdown"),
        h("a", { class: "btn btn-sm", href: `${base}?format=pdf`, download: "" }, "PDF")));
    }
    this.answerFoot.replaceChildren(...foot);
    this.answerFoot.hidden = !foot.length;
    if (foot.length) this.answer.hidden = false;
  }
}

let tabSeq = 0;
function tabs(panes) {
  const id = `tabs${++tabSeq}`;
  const bar = h("div", { class: "tabs", role: "tablist" });
  const wrap = h("div", {}, bar);
  panes.forEach(([label, content, cls], i) => {
    const pane = h("div", { class: "pane", role: "tabpanel", id: `${id}-${i}`, hidden: i !== 0 }, content);
    const btn = h("button", { type: "button", role: "tab", class: cls, "aria-selected": i === 0 ? "true" : "false", "aria-controls": `${id}-${i}`, onclick: () => {
      bar.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", "false"));
      wrap.querySelectorAll(".pane").forEach((p) => (p.hidden = true));
      btn.setAttribute("aria-selected", "true");
      pane.hidden = false;
    } }, label);
    bar.append(btn);
    wrap.append(pane);
  });
  return wrap;
}

// ---------------------------------------------------------------------------
// Adding a book: upload, then watch every ingestion step live
// ---------------------------------------------------------------------------
const STEP_TITLES = {
  upload: "Upload", validate: "Check the PDF", extract: "Extract text and structure", index_terms: "Parse the back-of-book index",
  library: "Write chapter files", chunk: "Split into chunks", graph: "Rebuild the concept graph", embed: "Embed new chunks", reload: "Reload the search indexes",
};
const fmtBytes = (n) => (n > 1e6 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.round(n / 1024)} KB`);
const kv = (pairs) => h("div", { class: "kv" }, pairs.filter(([, v]) => v != null && v !== "").map(([k, v]) => h("span", {}, `${k} `, h("b", {}, v))));

const STEP_DETAIL = {
  validate: (d) => kv([["title", d.title], ["author", d.author], ["pages", d.pages], ["size", d.size && fmtBytes(d.size)],
    ["outline entries", d.outline_entries], ["back-of-book index", d.has_index ? "yes" : "not found"], ["saved as", d.file]]),
  extract: (d) => {
    const f = d.focus;
    if (!f) return kv([["books", d.books], ["from cache", d.from_cache]]);
    return h("div", {},
      kv([["units", f.units], ["sections", f.sections], ["paragraphs", fmtNum(f.paragraphs)],
        ["page offset", f.page_offset != null ? `PDF = printed + ${f.page_offset}` : "not detected"], ["index starts", f.index_page && `PDF p. ${f.index_page}`],
        ["other books", `${d.from_cache} loaded from cache`]]),
      h("div", { class: "side-label" }, "Outline found"),
      h("ol", { class: "outline" }, f.outline.map((u) => h("li", {}, h("span", {}, u.title), h("span", { class: "meta" }, `pp. ${u.pages[0]}–${u.pages[1]}${u.part ? ` · ${u.part}` : ""}`)))));
  },
  index_terms: (d) => d.entries == null ? null : h("div", {}, kv([["entries", fmtNum(d.entries)], ["with pages", fmtNum(d.with_pages)]]),
    h("div", { class: "chips" }, (d.sample || []).map((t) => h("span", { class: "chip" }, t)))),
  library: (d) => d.files ? h("div", {}, kv([["folder", `library/${d.folder}`], ["files", d.files.length]]),
    h("ul", { class: "tree" }, d.files.slice(0, 14).map((f) => h("li", {}, `📄 ${f.split("/").slice(1).join("/")}`)), d.files.length > 14 ? h("li", {}, `… ${d.files.length - 14} more`) : null)) : null,
  chunk: (d) => h("div", {}, kv([["this book", d.book_chunks != null ? fmtNum(d.book_chunks) : null], ["median words", d.book_median_words ?? d.median_words],
    ["library total", fmtNum(d.total)]]),
    d.sample ? h("div", { class: "chunk-sample" }, h("div", { class: "hit-path" }, `${d.sample.header} · pp. ${d.sample.pages[0]}–${d.sample.pages[1]}`), h("p", { class: "snippet clamped" }, d.sample.text)) : null),
  graph: (d) => h("div", {}, kv([["concepts", `${fmtNum(d.concepts_before)} → ${fmtNum(d.concepts_after)}`], ["edges", `${fmtNum(d.edges_before)} → ${fmtNum(d.edges_after)}`],
    ["this book's concepts", d.book_concepts != null ? fmtNum(d.book_concepts) : null], ["new to the library", d.new_concepts], ["shared with other books", d.shared_concepts]]),
    d.new_sample?.length ? h("div", { class: "chips" }, d.new_sample.map((t) => h("span", { class: "chip fam" }, t))) : null),
  embed: (d) => kv([["embedded", d.embedded != null ? fmtNum(d.embedded) : null], ["already cached", d.cached != null ? fmtNum(d.cached) : null],
    ["tokens", d.tokens != null ? fmtNum(d.tokens) : null], ["requests", d.requests], ["model", d.model]]),
  reload: (d) => kv([["books", d.books], ["chunks", fmtNum(d.chunks)], ["BM25 terms", fmtNum(d.bm25_vocabulary)],
    ["vectors", d.vectors ? `${fmtNum(d.vectors[0])} × ${d.vectors[1]}` : "not built"], ["concepts", fmtNum(d.concepts)]]),
};

class IngestCard {
  constructor(filename, size) {
    this.steps = {};
    this.status = h("span", { class: "pill" }, "uploading");
    this.list = h("ol", { class: "steps" });
    this.foot = h("div", { class: "ingest-foot", hidden: true });
    this.el = h("article", { class: "turn" },
      h("section", { class: "trace ingest" },
        h("div", { class: "ingest-head" }, h("span", { class: "label" }, "Adding a book"), h("span", { class: "mono" }, filename),
          h("span", { class: "meta" }, fmtBytes(size)), this.status),
        h("div", { class: "trace-body" }, this.list, this.foot)));
    $("#empty")?.remove();
    thread.append(this.el);
    stickToBottom = true; maybeScroll();
  }

  step(id) {
    if (!this.steps[id]) {
      const title = h("b", {}, STEP_TITLES[id] || id);
      const msg = h("span", { class: "step-msg" });
      const meta = h("span", { class: "meta" });
      const bar = h("div", { class: "progress", hidden: true }, h("i"), h("span", { class: "progress-label" }));
      const logs = h("div", { class: "step-logs" });
      const detail = h("div", { class: "step-detail" });
      const li = h("li", { class: "step fam-llm running" }, h("span", { class: "step-dot" }),
        h("div", {}, h("div", { class: "llm-head" }, title, msg, meta), bar, logs, detail));
      this.list.append(li);
      this.steps[id] = { li, title, msg, meta, bar, logs, detail };
    }
    return this.steps[id];
  }

  uploadProgress(loaded, total) {
    const s = this.step("upload");
    this.setBar(s, loaded, total, `${fmtBytes(loaded)} of ${fmtBytes(total)}`);
    if (loaded >= total) { s.li.className = "step fam-ok"; s.msg.textContent = "sent to the server"; s.bar.hidden = true; }
  }

  setBar(s, done, total, label) {
    s.bar.hidden = false;
    s.bar.firstChild.style.width = `${Math.min(100, (100 * done) / Math.max(total, 1)).toFixed(1)}%`;
    s.bar.lastChild.textContent = label;
  }

  fail(message) {
    this.status.textContent = "failed"; this.status.className = "pill err";
    for (const s of Object.values(this.steps)) s.li.classList.remove("running");
    this.foot.hidden = false;
    this.foot.replaceChildren(h("div", { class: "error-box" }, message));
  }

  async attach(jobId) {
    this.status.textContent = "processing";
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/events`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        for (const line of chunk.split("\n")) if (line.startsWith("data: ")) this.handle(JSON.parse(line.slice(6)));
      }
    }
  }

  handle(ev) {
    if (ev.type === "step") {
      const s = this.step(ev.step);
      if (ev.title) s.title.textContent = ev.title;
      s.li.className = `step ${ev.status === "running" ? "fam-llm running" : ev.status === "error" ? "fam-err" : ev.status === "skipped" ? "fam-skip" : "fam-ok"}`;
      if (ev.status !== "running") {
        s.bar.hidden = true;
        s.meta.textContent = ev.duration_ms != null ? fmtMs(ev.duration_ms) : "";
        s.msg.textContent = ev.status === "error" ? ev.error : (ev.message || "");
        const render = STEP_DETAIL[ev.step];
        const view = ev.detail && render ? render(ev.detail) : null;
        s.detail.replaceChildren(...[view, ev.detail && Object.keys(ev.detail).length ? h("div", { class: "dbg" }, rawBlock("Raw detail", ev.detail)) : null].filter(Boolean));
      }
    } else if (ev.type === "progress") {
      this.setBar(this.step(ev.step), ev.done, ev.total, `${fmtNum(ev.done)} / ${fmtNum(ev.total)} ${ev.label}`);
    } else if (ev.type === "log") {
      this.step(ev.step).logs.append(h("div", {}, ev.message));
    } else if (ev.type === "done") {
      this.status.textContent = "ready"; this.status.className = "pill ok";
      this.foot.hidden = false;
      const title = ev.book?.title || "this book";
      this.foot.replaceChildren(
        h("div", { class: "ingest-done" }, h("b", {}, title), ` is in the library and searchable (${ev.duration_s}s).`),
        h("button", { class: "btn btn-primary btn-sm", type: "button", onclick: () => {
          input.value = `What is "${title}" about, and how is it organized?`; autosize(); input.focus();
        } }, "Ask about this book"));
      refreshInfo();
    } else if (ev.type === "error") {
      this.fail(ev.removed_file ? `${ev.message} The file was not added.` : ev.message);
    } else if (ev.type === "job" && ev.status === "error" && ev.error && this.status.textContent !== "failed") {
      this.fail(ev.error);
    }
    maybeScroll();
  }
}

function uploadBook(file) {
  if (!file) return;
  if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") {
    const card = new IngestCard(file.name, file.size);
    card.fail("Only PDF files can be added.");
    return;
  }
  const card = new IngestCard(file.name, file.size);
  const xhr = new XMLHttpRequest();  // XHR, not fetch: it reports upload progress
  xhr.open("POST", `/api/books?filename=${encodeURIComponent(file.name)}`);
  xhr.setRequestHeader("Content-Type", "application/pdf");
  xhr.upload.onprogress = (e) => e.lengthComputable && card.uploadProgress(e.loaded, e.total);
  xhr.onload = () => {
    let body = {};
    try { body = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
    if (xhr.status >= 200 && xhr.status < 300) { card.uploadProgress(file.size, file.size); card.attach(body.id); }
    else card.fail(body.detail || `Upload failed (HTTP ${xhr.status}).`);
  };
  xhr.onerror = () => card.fail("Upload failed: the server could not be reached.");
  xhr.send(file);
}

const bookInput = $("#book-file");
$("#add-book").addEventListener("click", () => bookInput.click());
bookInput.addEventListener("change", () => { uploadBook(bookInput.files[0]); bookInput.value = ""; });
let dragDepth = 0;
window.addEventListener("dragenter", (e) => { if ([...(e.dataTransfer?.types || [])].includes("Files")) { dragDepth++; document.body.classList.add("dropping"); } });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dropping"); } });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0; document.body.classList.remove("dropping");
  uploadBook(e.dataTransfer?.files?.[0]);
});

// ---------------------------------------------------------------------------
// Scrolling, composer, conversations
// ---------------------------------------------------------------------------
let stickToBottom = true;
scroller.addEventListener("scroll", () => {
  stickToBottom = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 120;
});
function maybeScroll() {
  if (stickToBottom) scroller.scrollTop = scroller.scrollHeight;
}

function autosize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 200) + "px";
}
input.addEventListener("input", autosize);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("#composer").requestSubmit();
  }
});

function setBusy(b) {
  state.busy = b;
  sendBtn.textContent = b ? "Stop" : "Send";
  sendBtn.classList.toggle("btn-primary", !b);
}

$("#composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (state.busy) { state.abort?.abort(); return; }
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  autosize();
  $("#empty")?.remove();
  stickToBottom = true;
  await ask(question);
});

async function ask(question) {
  const turn = new Turn(question);
  maybeScroll();
  setBusy(true);
  state.abort = new AbortController();
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, conversation_id: state.conversationId, effort: $("#effort").value, web: $("#web-search").checked }),
      signal: state.abort.signal,
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i);
        buf = buf.slice(i + 2);
        for (const line of chunk.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          const ev = JSON.parse(line.slice(6));
          if (ev.type === "conversation") {
            state.conversationId = ev.id;
            store.set("rag.conversation", ev.id);
            turn.convId = ev.id;
            turn.runIndex = ev.run_index;
            $("#topbar-title").textContent = question;
          } else turn.handle(ev);
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") turn.handle({ type: "error", message: "Stopped." });
    else turn.handle({ type: "error", message: err.message });
    turn.finish({ stop_reason: "error", answer: turn.text[turn.lastIteration] || "" });
  } finally {
    setBusy(false);
    loadConversations();
  }
}

async function loadConversations() {
  const list = await (await fetch("/api/conversations")).json();
  $("#conv-list").replaceChildren(...list.map((c) => {
    const del = h("button", { type: "button", class: "conv-del", title: "Delete this conversation", "aria-label": `Delete ${c.title || "conversation"}` }, "×");
    del.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!del.classList.contains("confirm")) {  // first click arms, second click deletes
        del.classList.add("confirm"); del.textContent = "Delete?";
        setTimeout(() => { del.classList.remove("confirm"); del.textContent = "×"; }, 3000);
        return;
      }
      const res = await fetch(`/api/conversations/${encodeURIComponent(c.id)}`, { method: "DELETE" });
      if (!res.ok) { del.textContent = "Busy"; return; }
      if (c.id === state.conversationId) { store.set("rag.conversation", null); location.reload(); return; }
      loadConversations();
    });
    return h("li", { class: "conv-item" },
      h("button", { type: "button", class: "conv-open", "aria-current": c.id === state.conversationId ? "true" : "false", title: c.title, onclick: () => openConversation(c.id) }, c.title || "Untitled"),
      del);
  }));
  return list;
}

async function openConversation(id) {
  if (state.busy) return;
  const conv = await (await fetch(`/api/conversations/${id}`)).json();
  state.conversationId = id;
  store.set("rag.conversation", id);
  if (mobile.matches) $(".app").classList.add("sidebar-hidden");
  thread.replaceChildren();
  $("#topbar-title").textContent = conv.title;
  conv.runs.forEach((run, runIndex) => {
    const turn = new Turn(run.question, { live: false, convId: id, runIndex });
    for (const ev of run.events) turn.handle(ev);
  });
  loadConversations();
  scroller.scrollTop = scroller.scrollHeight;
}

$("#new-chat").addEventListener("click", () => {
  if (state.busy) return;
  state.conversationId = null;
  store.set("rag.conversation", null);
  location.hash = "";
  window.location.reload();
});
$("#toggle-sidebar").addEventListener("click", () => $(".app").classList.toggle("sidebar-hidden"));
const debugToggle = $("#debug-mode");
debugToggle.checked = store.get("rag.debug") === "1";
document.body.classList.toggle("debug", debugToggle.checked);
debugToggle.addEventListener("change", () => {
  document.body.classList.toggle("debug", debugToggle.checked);
  store.set("rag.debug", debugToggle.checked ? "1" : null);
});
expandAll.addEventListener("change", () => document.querySelectorAll("details.tool").forEach((d) => (d.open = expandAll.checked)));

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
const EXAMPLES = [
  ["What is a saga, and how do orchestrated and choreographed sagas differ?", "vector + keyword"],
  ["Which books discuss bounded contexts, and how do their treatments differ?", "graph coverage"],
  ["How does Conway's Law connect to microservice boundaries?", "graph path"],
  ["Summarize chapter 3 of Learning Domain-Driven Design.", "filesystem"],
  ["When should I use the strangler fig pattern, and what are the pitfalls?", "hybrid"],
  ["How do architecture fitness functions work? Give examples.", "multi-book"],
];

const mobile = window.matchMedia("(max-width: 760px)");
if (mobile.matches) $(".app").classList.add("sidebar-hidden");

/** Catalog (for citation links), sidebar stats and tool legend. Re-run after a book is added. */
async function refreshInfo() {
  const info = await (await fetch("/api/info")).json();
  state.info = info;
  state.bookBySlug = {};
  state.bookByKey = [];
  for (const b of info.books) {
    state.bookBySlug[b.slug] = b;
    state.bookByKey.push([normKey(b.title), b.slug]);
  }
  $("#brand-sub").textContent = `${info.books.length} books · ${info.model}`;

  const st = info.stats;
  const rows = [
    ["Books", st.books], ["Chunks", fmtNum(st.chunks)], ["BM25 terms", fmtNum(st.bm25_vocabulary)],
    ["Vectors", st.vector_index ? `${fmtNum(st.vector_index.shape[0])} × ${st.vector_index.shape[1]}` : "not built"],
    ["Concepts", fmtNum(st.graph.concepts)], ["Graph edges", fmtNum(st.graph.edges)],
  ];
  $("#stats").replaceChildren(...rows.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));

  const byFam = {};
  for (const t of info.tools) (byFam[t.family] ||= []).push(t.name);
  $("#legend").replaceChildren(...Object.entries(FAMILIES).map(([fam, f]) => h("li", { class: `fam-${fam}` },
    h("span", { class: "tag" }, f.label),
    h("span", {}, f.desc, h("br"), h("span", { class: "tools" }, (byFam[fam] || []).join(", "))))));
  return info;
}

async function boot() {
  const info = await refreshInfo();
  const st = info.stats;
  const webBox = $("#web-search");
  const savedWeb = store.get("rag.web");
  webBox.checked = savedWeb == null ? info.web_search : savedWeb === "1";
  webBox.addEventListener("change", () => store.set("rag.web", webBox.checked ? "1" : "0"));
  $("#effort").replaceChildren(...info.efforts.map((e) => h("option", { value: e, selected: e === info.effort }, e)));
  $("#examples").replaceChildren(...EXAMPLES.map(([q, tag]) => h("button", { class: "example", type: "button", onclick: () => { input.value = q; autosize(); $("#composer").requestSubmit(); } }, q, h("small", {}, tag))));

  const problems = [];
  if (!info.anthropic_key) problems.push("ANTHROPIC_API_KEY is not set: add it to .env and restart.");
  if (!st.vector_index) problems.push(info.voyage_key ? "Vector index not built yet: run `uv run rag ingest`." : "VOYAGE_API_KEY is not set, so vector search is off (keyword, graph and filesystem search still work).");
  if (problems.length) {
    $("#banner").hidden = false;
    $("#banner").replaceChildren(...problems.map((p) => h("div", {}, p)));
  }
  const convs = await loadConversations();
  const last = store.get("rag.conversation");
  if (last && convs.some((c) => c.id === last)) await openConversation(last);
  // A book still being added (e.g. the page was reloaded mid-run): show its progress again.
  const running = (await (await fetch("/api/jobs")).json()).find((j) => j.status === "running" || j.status === "queued");
  if (running) new IngestCard(running.filename, running.size).attach(running.id);
  input.focus();
}

boot().catch((e) => {
  $("#banner").hidden = false;
  $("#banner").textContent = `Failed to load: ${e.message}`;
});
