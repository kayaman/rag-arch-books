"""Small text utilities shared by ingestion and search."""

from __future__ import annotations

import re
import unicodedata

# Soft hyphen variants PDFs use for line-break hyphenation ("Chap‐\nter").
_HYPHENS = "‐­-"
_LINEBREAK_HYPHEN = re.compile(rf"(\w)[{_HYPHENS}]\s*\n\s*(\w)")
_WS = re.compile(r"\s+")


def clean_block(text: str) -> str:
    """Turn a PDF text block (hard-wrapped lines) into one clean paragraph."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("‐", "-")
    text = _LINEBREAK_HYPHEN.sub(r"\1\2", text)
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    return _WS.sub(" ", text).strip()


def norm_key(text: str) -> str:
    """Aggressive normalization for fuzzy equality (titles, index terms)."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("’", "'").replace("‘", "'")
    return _WS.sub(" ", re.sub(r"[^a-z0-9' ]+", " ", text)).strip()


def slugify(text: str, max_len: int = 60) -> str:
    s = norm_key(text).replace("'", "")
    s = re.sub(r"\s+", "-", s).strip("-")
    return s[:max_len].rstrip("-") or "untitled"


# ---------------------------------------------------------------------------
# Tokenization for BM25 and graph term matching
# ---------------------------------------------------------------------------

STOPWORDS = frozenset(
    """a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each few
    for from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me more most my myself no nor not now of off on once only or
    other our ours ourselves out over own same she should so some such than that the their
    theirs them themselves then there these they this those through to too under until up
    very was we were what when where which while who whom why will with would you your yours
    yourself yourselves may might must shall us one two also e g i e etc via""".split()
)

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#]*(?:[-'][a-z0-9]+)*")


def light_stem(tok: str) -> str:
    """A deliberately tiny stemmer: plural/possessive folding only.

    Enough to match "microservices" with "microservice" without the surprises
    of a full Porter stemmer (which turns "architecture" into "architectur").
    """
    if tok.endswith("'s"):
        tok = tok[:-2]
    if len(tok) > 4:
        if tok.endswith("ies"):
            return tok[:-3] + "y"
        if tok.endswith("sses"):
            return tok[:-2]
        if tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
            return tok[:-1]
    return tok


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    toks = _TOKEN.findall(text.lower().replace("’", "'"))
    if not keep_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [light_stem(t) for t in toks]


def word_count(text: str) -> int:
    return len(text.split())
