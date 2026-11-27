"""Vector storage on a persistent ChromaDB collection.

coderag computes embeddings itself and passes them in, so Chroma's built-in embedding
function is never used. Similarity is cosine; scores are returned as ``1 - distance``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from coderag.models import Chunk

COLLECTION = "chunks"
_BATCH = 1000

log = logging.getLogger(__name__)


def _batches(items: Sequence[Any], size: int = _BATCH) -> Iterable[Sequence[Any]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def build_where(language: str | None = None, kind: str | None = None) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    if language:
        clauses.append({"language": language})
    if kind:
        clauses.append({"kind": kind})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class VectorStore:
    def __init__(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path),
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection = self._open()

    def _open(self):
        return self._client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def reset(self) -> None:
        try:
            self._client.delete_collection(COLLECTION)
        except Exception:  # missing collection: nothing to reset
            log.debug("no collection to delete", exc_info=True)
        self._collection = self._open()

    def count(self) -> int:
        return self._collection.count()

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings differ in length")
        for start in range(0, len(chunks), _BATCH):
            part = chunks[start : start + _BATCH]
            self._collection.upsert(
                ids=[c.id for c in part],
                documents=[c.text for c in part],
                metadatas=[c.metadata() for c in part],
                embeddings=[list(e) for e in embeddings[start : start + _BATCH]],
            )

    def delete(self, ids: Sequence[str]) -> None:
        for part in _batches(list(ids)):
            if part:
                self._collection.delete(ids=list(part))

    def query(
        self,
        embedding: Sequence[float],
        n: int,
        where: dict[str, Any] | None = None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        total = self.count()
        if total == 0 or n <= 0:
            return []
        res = self._collection.query(
            query_embeddings=[list(embedding)],
            n_results=min(n, total),
            where=where,
            include=["metadatas", "distances"],
        )
        ids = res["ids"][0]
        dists = (res.get("distances") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        return [
            (i, 1.0 - float(d), dict(m or {})) for i, d, m in zip(ids, dists, metas, strict=True)
        ]

    def get(self, ids: Sequence[str]) -> list[Chunk]:
        """Fetch chunks by id, in the order requested. Unknown ids are skipped."""
        if not ids:
            return []
        res = self._collection.get(ids=list(ids), include=["documents", "metadatas"])
        found = {
            i: Chunk.from_metadata(i, doc or "", dict(meta or {}))
            for i, doc, meta in zip(res["ids"], res["documents"], res["metadatas"], strict=True)
        }
        return [found[i] for i in ids if i in found]
