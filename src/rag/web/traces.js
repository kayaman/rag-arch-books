// Trace browser: lists data/traces/*.jsonl runs and shows each run's events.
const $ = (sel, el = document) => el.querySelector(sel);

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return el;
}

const fmtMs = (ms) => (ms == null ? "–" : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);
const fmtWhen = (s) => new Date(s * 1000).toLocaleString();
const short = (v, n = 140) => { const t = typeof v === "string" ? v : JSON.stringify(v); return t.length > n ? t.slice(0, n - 1) + "…" : t; };

let runs = [];
let current = null;

function summary(ev) {
  switch (ev.event) {
    case "run_start": return `${ev.question}  (${ev.config?.mode === "research" ? "research · " : ""}${ev.config?.model}, effort ${ev.config?.effort})`;
    case "llm_request": return `call ${ev.iteration}: ${ev.total_messages} messages, ${ev.new_messages?.length ?? 0} new${ev.params?.tool_choice ? `, tool_choice=${ev.params.tool_choice.type}` : ""}`;
    case "llm_end": return `call ${ev.iteration}: stop=${ev.stop_reason} · in ${ev.usage?.input_tokens} · cached ${ev.usage?.cache_read_input_tokens} · out ${ev.usage?.output_tokens} · first token ${fmtMs(ev.ttft_ms)} · ${fmtMs(ev.duration_ms)}${ev.request_id ? ` · ${ev.request_id}` : ""}`;
    case "tool_call": return `${ev.name}(${short(ev.input, 120)})`;
    case "tool_result": return ev.error ? `${ev.name} FAILED after ${fmtMs(ev.duration_ms)}: ${ev.error}` : `${ev.name} ok in ${fmtMs(ev.duration_ms)} · ${(ev.text || "").length.toLocaleString()} chars`;
    case "run_end": return `stop=${ev.stop_reason} · ${ev.iterations} LLM calls · ${ev.tool_calls} tool calls · ${fmtMs(ev.duration_ms)} · $${(ev.extras?.usage?.cost_usd ?? 0).toFixed(4)}`;
    case "error": return ev.error;
    case "bus": return `${ev.source} ⇢ ${ev.type} · round ${ev.round}${ev.caused_by ? ` · caused by ${ev.caused_by}` : ""} · ${short(ev.data, 110)}`;
    case "agent_start": return `${ev.config?.agent} on ${ev.config?.model} (effort ${ev.config?.effort}) · tools: ${(ev.config?.tools || []).join(", ") || "none"}`;
    case "agent_end": return `stop=${ev.stop_reason} · ${ev.iterations} LLM calls · ${ev.tool_calls} tool calls · ${fmtMs(ev.duration_ms)} · $${(ev.extras?.usage?.cost_usd ?? 0).toFixed(4)}`;
    default: return short(ev, 160);
  }
}

function renderList() {
  const q = $("#tr-search").value.trim().toLowerCase();
  const shown = runs.filter((r) => !q || (r.question || "").toLowerCase().includes(q));
  $("#tr-runs").replaceChildren(...(shown.length ? shown.map((r) => h("li", {},
    h("button", { type: "button", "aria-current": r.run_id === current ? "true" : "false", onclick: () => { location.hash = r.run_id; } },
      h("span", { class: "tr-q" }, r.question || r.run_id),
      h("span", { class: "tr-meta" },
        h("span", {}, fmtWhen(r.started_at)),
        h("span", { class: `tr-status ${r.status}` }, r.status),
        r.duration_ms != null ? h("span", {}, fmtMs(r.duration_ms)) : null,
        r.llm_calls != null ? h("span", {}, `${r.llm_calls} LLM · ${r.tool_calls} tools`) : null,
        r.cost_usd != null ? h("span", {}, `$${r.cost_usd.toFixed(4)}`) : null)))) : [h("li", { class: "tr-empty" }, runs.length ? "No runs match." : "No traces yet. Ask a question in the chat first.")]));
}

async function openRun(runId) {
  current = runId;
  renderList();
  const res = await fetch(`/api/traces/${encodeURIComponent(runId)}`);
  if (!res.ok) { $("#tr-detail").replaceChildren(h("div", { class: "tr-empty" }, `Could not load ${runId}.`)); return; }
  const { events } = await res.json();
  const meta = runs.find((r) => r.run_id === runId) || {};
  // Research runs: every line is tagged with the agent that produced it (bus events by their publisher).
  const who = (e) => e.scope ? `${e.scope.agent}:${e.scope.task}` : e.event === "bus" ? e.source : "";
  const agentOf = (e) => e.scope?.agent || (e.event === "bus" ? e.source : "run");
  const types = [...new Set(events.map((e) => e.event))];
  const agents = [...new Set(events.map(agentOf))];
  const hidden = new Set(), hiddenAgents = new Set();
  const research = agents.length > 1;
  const list = h("ul", { class: `tr-events${research ? " with-agent" : ""}` });
  const draw = () => list.replaceChildren(...events.filter((e) => !hidden.has(e.event) && !hiddenAgents.has(agentOf(e))).map((e) => h("li", { class: `ev-${e.event}` },
    h("details", {},
      h("summary", {}, h("span", { class: "tr-t" }, `${e.t.toFixed(2)} s`),
        research ? h("span", { class: "tr-agent", title: who(e) }, who(e)) : null,
        h("span", { class: "tr-ev" }, e.event), h("span", { class: "tr-sum", title: summary(e) }, summary(e))),
      h("pre", { class: "raw" }, JSON.stringify(e, null, 2))))));
  const chips = (label, values, set, count) => h("div", { class: "tr-filters", role: "group", "aria-label": label }, values.map((t) => {
    const box = h("input", { type: "checkbox", checked: true, onchange: () => { box.checked ? set.delete(t) : set.add(t); draw(); } });
    return h("label", {}, box, `${t} (${count(t)})`);
  }));
  const filters = h("div", {},
    chips("Show event types", types, hidden, (t) => events.filter((e) => e.event === t).length),
    research ? chips("Show agents", agents, hiddenAgents, (a) => events.filter((e) => agentOf(e) === a).length) : null);
  draw();
  $("#tr-detail").replaceChildren(
    h("h2", {}, meta.question || runId),
    h("div", { class: "tr-meta" }, h("span", {}, runId), meta.model ? h("span", {}, meta.model) : null, meta.started_at ? h("span", {}, fmtWhen(meta.started_at)) : null,
      h("span", {}, `${events.length} events · ${(meta.bytes / 1024 || 0).toFixed(0)} KB`)),
    filters, list);
}

async function boot() {
  runs = await (await fetch("/api/traces")).json();
  renderList();
  if (location.hash.length > 1) openRun(decodeURIComponent(location.hash.slice(1)));
}

$("#tr-search").addEventListener("input", renderList);
window.addEventListener("hashchange", () => location.hash.length > 1 && openRun(decodeURIComponent(location.hash.slice(1))));
boot();
