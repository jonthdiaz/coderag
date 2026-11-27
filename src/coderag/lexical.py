"""Okapi BM25 over code-aware tokens, persisted as JSON next to the vector store.

The index keeps per-document term frequencies (not just postings) so a single file's chunks
can be removed and re-added without rebuilding everything.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from coderag.tokenize import tokenize

FORMAT_VERSION = 1


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._tf: dict[str, dict[str, int]] = {}
        self._len: dict[str, int] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self._postings: dict[str, set[str]] = defaultdict(set)
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._tf)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._tf

    def add(self, doc_id: str, text: str, meta: dict[str, Any] | None = None) -> None:
        if doc_id in self._tf:
            self.remove([doc_id])
        terms = Counter(tokenize(text))
        self._tf[doc_id] = dict(terms)
        self._len[doc_id] = sum(terms.values())
        self._meta[doc_id] = dict(meta or {})
        self._total_len += self._len[doc_id]
        for term in terms:
            self._postings[term].add(doc_id)

    def remove(self, doc_ids: Iterable[str]) -> int:
        removed = 0
        for doc_id in doc_ids:
            tf = self._tf.pop(doc_id, None)
            if tf is None:
                continue
            removed += 1
            self._total_len -= self._len.pop(doc_id)
            self._meta.pop(doc_id, None)
            for term in tf:
                docs = self._postings.get(term)
                if docs is not None:
                    docs.discard(doc_id)
                    if not docs:
                        del self._postings[term]
        return removed

    def meta(self, doc_id: str) -> dict[str, Any]:
        return self._meta.get(doc_id, {})

    def idf(self, term: str) -> float:
        n = len(self._tf)
        df = len(self._postings.get(term, ()))
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        k: int = 10,
        accept: Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[tuple[str, float]]:
        """Top ``k`` (doc_id, score) pairs. ``accept`` filters on document metadata."""
        if not self._tf:
            return []
        avgdl = self._total_len / len(self._tf)
        scores: dict[str, float] = defaultdict(float)
        for term in set(tokenize(query)):
            docs = self._postings.get(term)
            if not docs:
                continue
            idf = self.idf(term)
            for doc_id in docs:
                tf = self._tf[doc_id][term]
                norm = self.k1 * (1 - self.b + self.b * self._len[doc_id] / avgdl)
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        if accept is not None:
            ranked = [(d, s) for d, s in ranked if accept(self._meta.get(d, {}))]
        return ranked[:k]

    # Persistence -------------------------------------------------------------------------

    def save(self, path: Path) -> None:
        payload = {
            "version": FORMAT_VERSION,
            "k1": self.k1,
            "b": self.b,
            "docs": {
                d: {"tf": self._tf[d], "meta": self._meta.get(d, {})} for d in sorted(self._tf)
            },
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        idx = cls()
        if not path.exists():
            return idx
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported BM25 index version in {path}")
        idx.k1, idx.b = payload["k1"], payload["b"]
        for doc_id, doc in payload["docs"].items():
            tf = {t: int(c) for t, c in doc["tf"].items()}
            idx._tf[doc_id] = tf
            idx._len[doc_id] = sum(tf.values())
            idx._meta[doc_id] = doc.get("meta", {})
            idx._total_len += idx._len[doc_id]
            for term in tf:
                idx._postings[term].add(doc_id)
        return idx
