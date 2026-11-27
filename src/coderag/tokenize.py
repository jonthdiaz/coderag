"""Code-aware tokenizer shared by BM25 and the hash embedder.

Identifiers are split on case changes, underscores, digits and path separators, so a query
for "user by id" can match ``getUserById`` and ``get_user_by_id``. The joined compound is kept
too, which lets an exact identifier query outrank a loose match on its parts.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

# HTTPServer -> HTTP, Server; getUserById -> get, User, By, Id; v2Api -> v, 2, Api
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

# Short English filler that shows up in natural-language queries. Words like "by", "get" and
# "id" stay because they carry meaning inside identifiers.
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "with",
    }
)


def split_identifier(word: str) -> list[str]:
    """``getUserById`` -> ``["get", "user", "by", "id"]``."""
    return [p.lower() for p in _PART.findall(word)]


_RAW = re.compile(r"[A-Za-z0-9_]+")


def _raw_words(text: str) -> Iterator[str]:
    # Everything outside [A-Za-z0-9_] is a separator (., /, -, ::, ...). Underscores are kept
    # here so snake_case compounds can be emitted whole before being split.
    for match in _RAW.finditer(text):
        yield match.group(0)


def tokenize(text: str, keep_compounds: bool = True) -> list[str]:
    """Tokenize text or code into lowercase terms.

    ``"parse_config(getUserById)"`` -> ``["parse", "config", "parse_config", "get", "user",
    "by", "id", "getuserbyid"]``.
    """
    out: list[str] = []
    for raw in _raw_words(text):
        words = [w for w in raw.split("_") if w]
        parts: list[str] = []
        for w in words:
            parts.extend(split_identifier(w))
        out.extend(p for p in parts if _keep(p))
        if keep_compounds and len(parts) > 1:
            compound = raw.lower().strip("_")
            if compound and len(compound) <= 64:
                out.append(compound)
    return out


def _keep(term: str) -> bool:
    if term in STOPWORDS:
        return False
    # Single letters are noise ("i", "x"), single digits less so but still rarely useful.
    return len(term) > 1
