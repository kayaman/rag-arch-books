"""Web search, from scratch: DuckDuckGo results + our own page reader.

    query --> DuckDuckGo HTML results page --> parse titles / URLs / snippets
          --> fetch the top pages (in parallel, SSRF-guarded, size/time capped)
          --> HTML -> readable paragraphs (html.parser, no readability library)
          --> pack paragraphs into passages --> BM25 against the query
          --> best passages per page, back to the agent

Only the result URLs come from a search engine; reading and ranking the pages
is done here, with the same BM25 scoring the library uses.

Web pages are untrusted input: their text is labelled as such for the model,
fetches are limited to public http(s) addresses (re-checked on every redirect),
and DuckDuckGo blocks or rate limits are reported, never worked around.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from rag.search.keyword import bm25_rank
from rag.text import word_count

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) LibraryRAG/0.1 (+local research assistant)"
SEARCH_URL = "https://html.duckduckgo.com/html/"
MAX_PAGE_BYTES = 2_000_000
TIMEOUT = 10
CACHE_TTL = 24 * 3600


class WebError(RuntimeError):
    """A web search or fetch failed; the message is shown to the model."""


# ---------------------------------------------------------------------------
# Safety: only public http(s) addresses
# ---------------------------------------------------------------------------


def check_public_url(url: str) -> str:
    """Raise WebError unless url is http(s) and its host resolves only to public IPs."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise WebError(f"only http(s) URLs can be fetched, not {url!r}")
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise WebError(f"cannot resolve {parts.hostname}: {e}") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global or ip.is_multicast:
            raise WebError(f"refusing to fetch {parts.hostname}: it resolves to a non-public address ({ip})")
    return url


class _SafeRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_public_url(newurl)  # a public page must not bounce us to an internal one
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_SafeRedirects())


def http_get(url: str, *, data: bytes | None = None) -> tuple[str, str, str]:
    """GET (or POST form data) a public URL. Returns (final_url, content_type, text)."""
    check_public_url(url)
    req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain;q=0.9,*/*;q=0.1"})
    try:
        with _opener.open(req, timeout=TIMEOUT) as resp:
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read(MAX_PAGE_BYTES + 1)
            charset = resp.headers.get_content_charset() or "utf-8"
            final = resp.geturl()
            status = resp.status
    except urllib.error.HTTPError as e:
        raise WebError(f"HTTP {e.code} from {urllib.parse.urlsplit(url).hostname}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise WebError(f"could not fetch {url}: {getattr(e, 'reason', e)}") from None
    if status == 202:
        raise WebError("the server accepted but did not answer the request (often a rate limit); try again later")
    return final, ctype, raw[:MAX_PAGE_BYTES].decode(charset, errors="replace")


# ---------------------------------------------------------------------------
# DuckDuckGo results page -> results
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str = ""


class _DDGParser(HTMLParser):
    """Collects <a class="result__a"> (title + link) and <a class="result__snippet">."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._mode: str | None = None
        self._buf: list[str] = []
        self._href = ""

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        a = dict(attrs)
        classes = (a.get("class") or "").split()
        if "result__a" in classes:
            self._mode, self._buf, self._href = "title", [], a.get("href") or ""
        elif "result__snippet" in classes:
            self._mode, self._buf = "snippet", []

    def handle_data(self, data):
        if self._mode:
            self._buf.append(data)

    def handle_endtag(self, tag):
        if tag != "a" or not self._mode:
            return
        text = " ".join("".join(self._buf).split())
        if self._mode == "title":
            url = _unwrap_ddg_link(self._href)
            if url:
                self.results.append(SearchResult(text, url))
        elif self._mode == "snippet" and self.results and not self.results[-1].snippet:
            self.results[-1].snippet = text
        self._mode = None


def _unwrap_ddg_link(href: str) -> str | None:
    """'//duckduckgo.com/l/?uddg=<url>&rut=…' -> '<url>'. Ads (y.js) and non-http links -> None."""
    if href.startswith("//"):
        href = "https:" + href
    parts = urllib.parse.urlsplit(href)
    if parts.netloc.endswith("duckduckgo.com"):
        if parts.path.startswith("/y.js"):
            return None  # sponsored result
        href = urllib.parse.parse_qs(parts.query).get("uddg", [""])[0]
    return href if href.startswith(("http://", "https://")) else None


def parse_ddg_results(html: str) -> list[SearchResult]:
    p = _DDGParser()
    p.feed(html)
    seen, out = set(), []
    for r in p.results:
        if r.url not in seen:
            seen.add(r.url)
            out.append(r)
    return out


def search_duckduckgo(query: str, k: int = 8) -> list[SearchResult]:
    _, _, html = http_get(SEARCH_URL, data=urllib.parse.urlencode({"q": query}).encode())
    results = parse_ddg_results(html)
    if not results:
        if "anomaly" in html.lower() or "captcha" in html.lower():
            raise WebError("DuckDuckGo is rate-limiting this client right now; try again in a few minutes")
        return []
    return results[:k]


# ---------------------------------------------------------------------------
# HTML -> readable paragraphs
# ---------------------------------------------------------------------------

_SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "iframe", "template", "button", "select"}
_BLOCK = {"p", "div", "section", "article", "main", "li", "ul", "ol", "table", "tr", "td", "th", "pre", "blockquote",
          "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr", "dd", "dt", "figcaption"}


class _TextExtractor(HTMLParser):
    """A small readability pass: drop chrome (nav, footer, scripts…), keep headings, paragraphs, list items."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.paragraphs: list[str] = []
        self._buf: list[str] = []
        self._skip = 0
        self._in_title = False
        self._prefix = ""

    def _flush(self):
        text = " ".join("".join(self._buf).split())
        if text:
            self.paragraphs.append(self._prefix + text)
        self._buf, self._prefix = [], ""

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in _BLOCK:
            self._flush()
            if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self._prefix = "#" * int(tag[1]) + " "
            elif tag == "li":
                self._prefix = "- "

    def handle_endtag(self, tag):
        if tag in _SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in _BLOCK:
            self._flush()

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self._buf.append(data)

    def close(self):
        super().close()
        self._flush()


def html_to_text(html: str) -> tuple[str, list[str]]:
    """(title, paragraphs). Very short fragments (menus, buttons) are dropped."""
    p = _TextExtractor()
    p.feed(html)
    p.close()
    paras = [x for x in p.paragraphs if word_count(x) >= 4 or x.startswith("#")]
    return " ".join(p.title.split()), paras


def passages(paragraphs: list[str], target_words: int = 140) -> list[str]:
    """Pack consecutive paragraphs into ~target_words passages (headings start a new one)."""
    out, buf, n = [], [], 0
    for para in paragraphs:
        w = word_count(para)
        only_headings = all(x.startswith("#") for x in buf)
        if buf and not only_headings and (n + w > target_words or para.startswith("#")):
            out.append("\n".join(buf))
            buf, n = [], 0
        buf.append(para)
        n += w
    if buf:
        out.append("\n".join(buf))
    return out


# ---------------------------------------------------------------------------
# Fetching pages (with an on-disk cache)
# ---------------------------------------------------------------------------


@dataclass
class Page:
    url: str
    title: str
    paragraphs: list[str] = field(default_factory=list)
    error: str | None = None


class WebReader:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, url: str) -> Path:
        return self.cache_dir / (hashlib.sha1(url.encode()).hexdigest()[:24] + ".json")

    def fetch(self, url: str) -> Page:
        path = self._cache_path(url)
        if path.exists() and time.time() - path.stat().st_mtime < CACHE_TTL:
            return Page(**json.loads(path.read_text()))
        try:
            final, ctype, body = http_get(url)
        except WebError as e:
            return Page(url, "", error=str(e))
        if "html" in ctype or body.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
            title, paras = html_to_text(body)
        elif ctype.startswith("text/"):
            title, paras = "", [p.strip() for p in body.split("\n\n") if p.strip()]
        else:
            return Page(url, "", error=f"unsupported content type {ctype or 'unknown'} (only HTML and plain text are read)")
        page = Page(final, title or final, paras)
        path.write_text(json.dumps(page.__dict__))
        return page

    def best_passages(self, page: Page, query: str, k: int) -> list[tuple[str, float]]:
        chunks = passages(page.paragraphs)
        if not query.strip():
            return [(c, 0.0) for c in chunks[:k]]
        ranked = [(chunks[i], s) for i, s in bm25_rank(chunks, query) if s > 0][:k]
        return ranked or [(c, 0.0) for c in chunks[:1]]

    def search(self, query: str, k: int = 5, fetch: int = 3, passages_per_page: int = 2) -> dict:
        results = search_duckduckgo(query, k)
        pages: dict[str, Page] = {}  # keyed by the URL we asked for (a page may redirect)
        to_fetch = [r.url for r in results[:fetch]]
        if to_fetch:
            with ThreadPoolExecutor(max_workers=len(to_fetch)) as pool:
                pages = dict(zip(to_fetch, pool.map(self.fetch, to_fetch)))
        out = []
        for i, r in enumerate(results):
            page = pages.get(r.url)
            entry = {"rank": i + 1, "title": r.title, "url": r.url, "snippet": r.snippet, "fetched": page is not None}
            if page is not None:
                if page.error:
                    entry["error"] = page.error
                else:
                    entry["passages"] = [{"text": t, "score": round(s, 3)} for t, s in self.best_passages(page, query, passages_per_page)]
            out.append(entry)
        return {"query": query, "engine": "duckduckgo", "results": out}
