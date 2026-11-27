"""Query the index: vector, BM25, or both fused with RRF, then optionally reranked."""

from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coderag.config import Config
from coderag.embeddings import Embedder, make_embedder
from coderag.fusion import reciprocal_rank_fusion
from coderag.indexer import IndexPaths, Manifest
from coderag.lexical import BM25Index
from coderag.models import SearchResult
from coderag.rerank import FlashRankReranker, RerankUnavailable
from coderag.store import VectorStore, build_where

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

    def reload(self) -> None:
        """Pick up changes after a reindex."""
        self.bm25 = BM25Index.load(self.paths.bm25)

    # Retrievers --------------------------------------------------------------------------

    def _vector(self, query: str, n: int, filters: Filters) -> list[tuple[str, float]]:
        where = build_where(filters.language, filters.kind)
        # Chroma can't filter by glob, so over-fetch and filter here.
        fetch = n * 4 if filters.path_glob else n
        hits = self.store.query(self.embedder.embed_query(query), fetch, where)
        return [(cid, score) for cid, score, meta in hits if filters.accepts(meta)][:n]

    def _bm25(self, query: str, n: int, filters: Filters) -> list[tuple[str, float]]:
        accept = filters.accepts if filters.active else None
        return self.bm25.search(query, n, accept)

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
        lists: list[list[tuple[str, float]]] = []
        if mode in ("vector", "hybrid"):
            lists.append(self._vector(query, n, filters))
            for r, (cid, _) in enumerate(lists[-1], 1):
                ranks.setdefault(cid, {})["vector"] = r
        if mode in ("bm25", "hybrid"):
            lists.append(self._bm25(query, n, filters))
            for r, (cid, _) in enumerate(lists[-1], 1):
                ranks.setdefault(cid, {})["bm25"] = r

        if mode == "hybrid":
            scored = reciprocal_rank_fusion(
                [[cid for cid, _ in hits] for hits in lists], k=self.cfg.search.rrf_k
            )
        else:
            scored = lists[0]  # raw cosine similarity or BM25 score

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
