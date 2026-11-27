"""Query the index: vector, BM25, or both fused with RRF, then optionally reranked."""

from __future__ import annotations

import fnmatch
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pathspec

from coderag.config import Config
from coderag.embeddings import Embedder, make_embedder
from coderag.fusion import reciprocal_rank_fusion
from coderag.indexer import IndexPaths, Manifest
from coderag.lexical import BM25Index
from coderag.models import SearchResult
from coderag.rerank import FlashRankReranker, RerankUnavailable
from coderag.store import VectorStore, build_where
from coderag.tokenize import tokenize

MODES = ("vector", "bm25", "hybrid")
log = logging.getLogger(__name__)


class IndexNotFound(RuntimeError):
    pass


@dataclass(frozen=True)
class Filters:
    language: str | None = None
    kind: str | None = None
    # Glob on the repo-relative path, e.g. "src/**" or "*.go". "**" crosses directories.
    path_glob: str | None = None

    @property
    def active(self) -> bool:
        return bool(self.language or self.kind or self.path_glob)

    def accepts(self, meta: dict[str, Any]) -> bool:
        if self.language and meta.get("language") != self.language:
            return False
        if self.kind and meta.get("kind") != self.kind:
            return False
        return not self.path_glob or path_matches(str(meta.get("path", "")), self.path_glob)


def path_matches(path: str, pattern: str) -> bool:
    if fnmatch.fnmatchcase(path, pattern):
        return True
    # Let "src/**/x.py" also match "src/x.py", the way most people expect.
    return "**/" in pattern and fnmatch.fnmatchcase(path, pattern.replace("**/", ""))


PROSE_LANGUAGES = frozenset({"markdown", "rst", "text"})
_TEST_WORDS = frozenset({"test", "tests", "spec", "specs"})
_DOC_WORDS = frozenset({"doc", "docs", "documentation", "readme", "guide"})


def demote(score: float, weight: float) -> float:
    """Scale a score down by ``weight``. Negative scores (cosine) move further down, not up."""
    return score - (1.0 - weight) * abs(score)


def apply_priors(
    scored: list[tuple[str, float]],
    weight_of: Callable[[str], float],
) -> list[tuple[str, float]]:
    """Multiply each chunk's score by ``weight_of(chunk_id)`` and re-sort, keeping ties stable."""
    out = []
    for cid, score in scored:
        w = weight_of(cid)
        out.append((cid, demote(score, w) if w != 1.0 else score))
    return sorted(out, key=lambda kv: -kv[1])


class Searcher:
    def __init__(self, repo_root: Path, cfg: Config, embedder: Embedder | None = None) -> None:
        self.repo_root = repo_root.resolve()
        self.cfg = cfg
        self.paths = IndexPaths(cfg.index_path(self.repo_root))
        if not self.paths.manifest.exists():
            raise IndexNotFound(
                f"no index at {self.paths.root}; run `coderag index {self.repo_root}` first"
            )
        self.embedder = embedder or make_embedder(cfg.embedding)
        manifest = Manifest.load(self.paths.manifest)
        if manifest.embedder and manifest.embedder != self.embedder.name:
            raise IndexNotFound(
                f"index was built with {manifest.embedder} but the configured embedder is "
                f"{self.embedder.name}; re-run `coderag index`"
            )
        self.store = VectorStore(self.paths.vectors)
        self.bm25 = BM25Index.load(self.paths.bm25)
        self._reranker: FlashRankReranker | None = None
        self._rerank_failed = False
        self._test_spec = pathspec.GitIgnoreSpec.from_lines(cfg.search.test_patterns)

    def reload(self) -> None:
        """Pick up changes after a reindex."""
        self.bm25 = BM25Index.load(self.paths.bm25)

    # Retrievers --------------------------------------------------------------------------

    def _vector(self, query: str, n: int, filters: Filters, metas: dict[str, dict[str, Any]]):
        where = build_where(filters.language, filters.kind)
        # Chroma can't filter by glob, so over-fetch and filter here.
        fetch = n * 4 if filters.path_glob else n
        hits = self.store.query(self.embedder.embed_query(query), fetch, where)
        out = []
        for cid, score, meta in hits:
            if filters.accepts(meta):
                metas[cid] = meta
                out.append((cid, score))
        return out[:n]

    def _bm25(self, query: str, n: int, filters: Filters, metas: dict[str, dict[str, Any]]):
        accept = filters.accepts if filters.active else None
        hits = self.bm25.search(query, n, accept)
        for cid, _ in hits:
            metas[cid] = self.bm25.meta(cid)
        return hits

    def _prior(self, query: str, metas: dict[str, dict[str, Any]]) -> Callable[[str], float]:
        """Per-chunk score multiplier: demote tests and prose unless the query asks for them."""
        words = set(tokenize(query))
        test_w = 1.0 if words & _TEST_WORDS else self.cfg.search.test_weight
        doc_w = 1.0 if words & _DOC_WORDS else self.cfg.search.doc_weight

        def weight_of(cid: str) -> float:
            meta = metas.get(cid, {})
            w = 1.0
            if test_w != 1.0 and self._test_spec.match_file(str(meta.get("path", ""))):
                w *= test_w
            if doc_w != 1.0 and meta.get("language") in PROSE_LANGUAGES:
                w *= doc_w
            return w

        return weight_of

    # Public API --------------------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int | None = None,
        mode: str | None = None,
        filters: Filters | None = None,
        rerank: bool | None = None,
        include_text: bool = True,
    ) -> list[SearchResult]:
        k = k or self.cfg.search.k
        mode = mode or self.cfg.search.mode
        filters = filters or Filters()
        rerank = self.cfg.search.rerank if rerank is None else rerank
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if not query.strip():
            return []

        n = max(self.cfg.search.candidates, k)
        ranks: dict[str, dict[str, int]] = {}
        metas: dict[str, dict[str, Any]] = {}
        lists: list[list[tuple[str, float]]] = []
        if mode in ("vector", "hybrid"):
            lists.append(self._vector(query, n, filters, metas))
            for r, (cid, _) in enumerate(lists[-1], 1):
                ranks.setdefault(cid, {})["vector"] = r
        if mode in ("bm25", "hybrid"):
            lists.append(self._bm25(query, n, filters, metas))
            for r, (cid, _) in enumerate(lists[-1], 1):
                ranks.setdefault(cid, {})["bm25"] = r

        if mode == "hybrid":
            scored = reciprocal_rank_fusion(
                [[cid for cid, _ in hits] for hits in lists], k=self.cfg.search.rrf_k
            )
        else:
            scored = lists[0]  # raw cosine similarity or BM25 score

        scored = apply_priors(scored, self._prior(query, metas))

        if rerank:
            scored = self._apply_rerank(query, scored, k)

        top = scored[:k]
        chunks = {c.id: c for c in self.store.get([cid for cid, _ in top])}
        results = []
        for cid, score in top:
            c = chunks.get(cid)
            if c is None:  # index is mid-update; skip rather than fail
                continue
            results.append(
                SearchResult(
                    chunk_id=cid,
                    path=c.path,
                    language=c.language,
                    kind=c.kind,
                    symbol=c.symbol,
                    start_line=c.start_line,
                    end_line=c.end_line,
                    score=round(score, 6),
                    ranks=ranks.get(cid, {}),
                    text=c.text if include_text else None,
                )
            )
        return results

    def _apply_rerank(
        self, query: str, scored: list[tuple[str, float]], k: int
    ) -> list[tuple[str, float]]:
        if self._rerank_failed:
            return scored
        if self._reranker is None:
            try:
                self._reranker = FlashRankReranker(
                    self.cfg.search.rerank_model, self.paths.root / "models"
                )
            except RerankUnavailable as exc:
                log.warning("rerank disabled: %s", exc)
                self._rerank_failed = True
                return scored
        # Rerank a window a bit wider than k; cross-encoders are slow per pair.
        window = scored[: max(k * 3, 20)]
        chunks = {c.id: c for c in self.store.get([cid for cid, _ in window])}
        docs = [(cid, chunks[cid].embedding_text()) for cid, _ in window if cid in chunks]
        reranked = self._reranker.rerank(query, docs)
        return reranked + scored[len(window) :]

    def get_chunk(self, chunk_id: str) -> SearchResult | None:
        found = self.store.get([chunk_id])
        if not found:
            return None
        c = found[0]
        return SearchResult(
            chunk_id=c.id,
            path=c.path,
            language=c.language,
            kind=c.kind,
            symbol=c.symbol,
            start_line=c.start_line,
            end_line=c.end_line,
            score=0.0,
            text=c.text,
        )
