"""Incremental indexing.

A manifest records the SHA-256 of every indexed file and the ids of the chunks it produced.
On each run:

* unchanged files are skipped entirely (no chunking, no embedding);
* changed files have their old chunks deleted, then are re-chunked and re-embedded;
* files that disappeared have their chunks deleted;
* if the embedder or the chunker version changed, everything is rebuilt, because vectors
  from different models can't share a collection.

The manifest is written last. If a run dies halfway, the next run re-processes the files that
were in flight rather than trusting a half-updated index.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from coderag.chunking import CHUNKER_VERSION, chunk_file
from coderag.config import Config
from coderag.discovery import discover
from coderag.embeddings import Embedder, make_embedder
from coderag.lexical import BM25Index
from coderag.models import Chunk
from coderag.store import VectorStore

MANIFEST_VERSION = 1
log = logging.getLogger(__name__)


@dataclass
class IndexPaths:
    root: Path

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    @property
    def bm25(self) -> Path:
        return self.root / "bm25.json"

    @property
    def vectors(self) -> Path:
        return self.root / "chroma"

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        # Keep the index out of the user's commits without touching their .gitignore.
        gi = self.root / ".gitignore"
        if not gi.exists():
            gi.write_text("*\n")


@dataclass
class FileEntry:
    sha256: str
    language: str
    chunk_ids: list[str]


@dataclass
class Manifest:
    embedder: str = ""
    chunker_version: int = CHUNKER_VERSION
    indexed_at: str = ""
    files: dict[str, FileEntry] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Manifest:
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("version") != MANIFEST_VERSION:
            return cls()
        return cls(
            embedder=raw.get("embedder", ""),
            chunker_version=raw.get("chunker_version", 0),
            indexed_at=raw.get("indexed_at", ""),
            files={p: FileEntry(**e) for p, e in raw.get("files", {}).items()},
        )

    def save(self, path: Path) -> None:
        payload = {
            "version": MANIFEST_VERSION,
            "embedder": self.embedder,
            "chunker_version": self.chunker_version,
            "indexed_at": self.indexed_at,
            "files": {p: asdict(e) for p, e in sorted(self.files.items())},
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    @property
    def chunk_count(self) -> int:
        return sum(len(e.chunk_ids) for e in self.files.values())


@dataclass
class IndexStats:
    files_scanned: int = 0
    files_added: int = 0
    files_changed: int = 0
    files_unchanged: int = 0
    files_deleted: int = 0
    chunks_embedded: int = 0
    chunks_removed: int = 0
    full_rebuild: bool = False
    rebuild_reason: str = ""
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


class Indexer:
    def __init__(self, repo_root: Path, cfg: Config, embedder: Embedder | None = None) -> None:
        self.repo_root = repo_root.resolve()
        self.cfg = cfg
        self.embedder = embedder or make_embedder(cfg.embedding)
        self.paths = IndexPaths(cfg.index_path(self.repo_root))

    def run(self, full: bool = False, progress: Callable[[str], None] | None = None) -> IndexStats:
        t0 = time.perf_counter()
        say = progress or (lambda _msg: None)
        self.paths.ensure()
        stats = IndexStats()

        manifest = Manifest.load(self.paths.manifest)
        store = VectorStore(self.paths.vectors)
        bm25 = BM25Index.load(self.paths.bm25)

        reason = ""
        if full:
            reason = "requested"
        elif manifest.files and manifest.embedder != self.embedder.name:
            reason = f"embedder changed ({manifest.embedder} -> {self.embedder.name})"
        elif manifest.files and manifest.chunker_version != CHUNKER_VERSION:
            reason = "chunker version changed"
        if reason:
            say(f"full rebuild: {reason}")
            store.reset()
            bm25 = BM25Index()
            manifest = Manifest()
            stats.full_rebuild, stats.rebuild_reason = True, reason

        seen: set[str] = set()
        stale_ids: list[str] = []
        pending: list[tuple[str, FileEntry, list[Chunk]]] = []

        for src in discover(self.repo_root, self.cfg.index):
            stats.files_scanned += 1
            seen.add(src.path)
            digest = sha256_file(src.abs_path)
            old = manifest.files.get(src.path)
            if old is not None and old.sha256 == digest:
                stats.files_unchanged += 1
                continue
            if old is not None:
                stats.files_changed += 1
                stale_ids.extend(old.chunk_ids)
            else:
                stats.files_added += 1
            text = src.abs_path.read_text(encoding="utf-8", errors="replace")
            chunks = _dedupe(chunk_file(src.path, src.language, text, self.cfg.chunking))
            entry = FileEntry(
                sha256=digest, language=src.language, chunk_ids=[c.id for c in chunks]
            )
            pending.append((src.path, entry, chunks))

        for path in sorted(set(manifest.files) - seen):
            stats.files_deleted += 1
            stale_ids.extend(manifest.files.pop(path).chunk_ids)

        if stale_ids:
            store.delete(stale_ids)
            bm25.remove(stale_ids)
            stats.chunks_removed = len(stale_ids)

        new_chunks = [c for _, _, chunks in pending for c in chunks]
        if new_chunks:
            say(f"embedding {len(new_chunks)} chunks from {len(pending)} files")
        batch = max(1, self.cfg.embedding.batch_size) * 4
        for i in range(0, len(new_chunks), batch):
            part = new_chunks[i : i + batch]
            vectors = self.embedder.embed_documents([c.embedding_text() for c in part])
            store.upsert(part, vectors)
            for c in part:
                bm25.add(c.id, c.embedding_text(), c.metadata())
            stats.chunks_embedded += len(part)
            say(f"  {stats.chunks_embedded}/{len(new_chunks)}")

        for path, entry, _ in pending:
            manifest.files[path] = entry
        manifest.embedder = self.embedder.name
        manifest.chunker_version = CHUNKER_VERSION
        manifest.indexed_at = datetime.now(UTC).isoformat(timespec="seconds")
        bm25.save(self.paths.bm25)
        manifest.save(self.paths.manifest)

        stats.seconds = round(time.perf_counter() - t0, 3)
        return stats


def _dedupe(chunks: list[Chunk]) -> list[Chunk]:
    """Drop exact duplicate chunks inside one file (same id), keeping the first."""
    seen: set[str] = set()
    out = []
    for c in chunks:
        if c.id not in seen:
            seen.add(c.id)
            out.append(c)
    return out


def index_status(repo_root: Path, cfg: Config) -> dict[str, Any]:
    paths = IndexPaths(cfg.index_path(repo_root.resolve()))
    manifest = Manifest.load(paths.manifest)
    languages = Counter(e.language for e in manifest.files.values())
    return {
        "repo": str(repo_root.resolve()),
        "index_dir": str(paths.root),
        "indexed": bool(manifest.files),
        "indexed_at": manifest.indexed_at or None,
        "embedder": manifest.embedder or None,
        "files": len(manifest.files),
        "chunks": manifest.chunk_count,
        "languages": dict(sorted(languages.items())),
    }
