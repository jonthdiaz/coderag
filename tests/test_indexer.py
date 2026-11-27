from pathlib import Path

import pytest

from coderag.embeddings import HashEmbedder
from coderag.indexer import Indexer, IndexPaths, Manifest, index_status
from coderag.lexical import BM25Index
from coderag.store import VectorStore


class CountingEmbedder(HashEmbedder):
    """HashEmbedder that records which texts it was asked to embed."""

    def __init__(self, dim: int = 256) -> None:
        super().__init__(dim=dim)
        self.embedded: list[str] = []

    def embed_documents(self, texts):
        self.embedded.extend(texts)
        return super().embed_documents(texts)


@pytest.fixture
def embedder():
    return CountingEmbedder()


def _run(repo: Path, config, embedder, **kw):
    return Indexer(repo, config, embedder=embedder).run(**kw)


def _paths(repo: Path) -> IndexPaths:
    return IndexPaths(repo / ".coderag")


def _chunk_paths(repo: Path) -> set[str]:
    manifest = Manifest.load(_paths(repo).manifest)
    store = VectorStore(_paths(repo).vectors)
    ids = [cid for e in manifest.files.values() for cid in e.chunk_ids]
    return {c.path for c in store.get(ids)}


def test_first_run_indexes_every_file(sample_repo, config, embedder):
    stats = _run(sample_repo, config, embedder)
    assert stats.files_added == stats.files_scanned == 6
    assert stats.chunks_embedded == len(embedder.embedded) > 0
    store = VectorStore(_paths(sample_repo).vectors)
    bm25 = BM25Index.load(_paths(sample_repo).bm25)
    assert store.count() == len(bm25) == stats.chunks_embedded


def test_reindexing_unchanged_repo_embeds_nothing(sample_repo, config, embedder):
    _run(sample_repo, config, embedder)
    embedder.embedded.clear()
    stats = _run(sample_repo, config, embedder)
    assert stats.chunks_embedded == 0
    assert embedder.embedded == []
    assert stats.files_unchanged == stats.files_scanned


def test_editing_one_file_reembeds_only_that_file(sample_repo, config, embedder):
    _run(sample_repo, config, embedder)
    before = Manifest.load(_paths(sample_repo).manifest)
    old_ids = set(before.files["users/store.py"].chunk_ids)

    target = sample_repo / "users" / "store.py"
    target.write_text(target.read_text().replace("strip().lower()", "strip().casefold()"))
    embedder.embedded.clear()
    stats = _run(sample_repo, config, embedder)

    assert stats.files_changed == 1
    assert stats.files_unchanged == stats.files_scanned - 1
    assert embedder.embedded and all(t.startswith("users/store.py") for t in embedder.embedded)
    assert stats.chunks_removed == len(old_ids)

    after = Manifest.load(_paths(sample_repo).manifest)
    new_ids = set(after.files["users/store.py"].chunk_ids)
    store = VectorStore(_paths(sample_repo).vectors)
    bm25 = BM25Index.load(_paths(sample_repo).bm25)
    # The edited function's old chunk is gone from both indexes; its new version is present.
    stale = old_ids - new_ids
    assert stale
    assert store.get(sorted(stale)) == []
    assert not any(cid in bm25 for cid in stale)
    texts = " ".join(c.text for c in store.get(sorted(new_ids)))
    assert "casefold" in texts and "strip().lower()" not in texts
    # Other files' chunks were untouched.
    assert before.files["web/api.ts"].chunk_ids == after.files["web/api.ts"].chunk_ids


def test_deleting_a_file_removes_its_chunks(sample_repo, config, embedder):
    _run(sample_repo, config, embedder)
    ids = Manifest.load(_paths(sample_repo).manifest).files["payments/charge.go"].chunk_ids
    (sample_repo / "payments" / "charge.go").unlink()
    stats = _run(sample_repo, config, embedder)

    assert stats.files_deleted == 1
    assert stats.chunks_removed == len(ids)
    assert "payments/charge.go" not in Manifest.load(_paths(sample_repo).manifest).files
    assert VectorStore(_paths(sample_repo).vectors).get(ids) == []
    assert not any(cid in BM25Index.load(_paths(sample_repo).bm25) for cid in ids)
    assert "payments/charge.go" not in _chunk_paths(sample_repo)


def test_new_file_is_added_incrementally(sample_repo, config, embedder):
    _run(sample_repo, config, embedder)
    (sample_repo / "users" / "audit.py").write_text("def record_login(user):\n    pass\n")
    embedder.embedded.clear()
    stats = _run(sample_repo, config, embedder)
    assert stats.files_added == 1
    assert all(t.startswith("users/audit.py") for t in embedder.embedded)


def test_changing_embedder_forces_full_rebuild(sample_repo, config, embedder):
    first = _run(sample_repo, config, embedder)
    other = CountingEmbedder(dim=128)
    stats = _run(sample_repo, config, other)
    assert stats.full_rebuild and "embedder changed" in stats.rebuild_reason
    assert stats.chunks_embedded == first.chunks_embedded
    assert VectorStore(_paths(sample_repo).vectors).count() == first.chunks_embedded


def test_full_flag_rebuilds(sample_repo, config, embedder):
    first = _run(sample_repo, config, embedder)
    stats = _run(sample_repo, config, embedder, full=True)
    assert stats.full_rebuild
    assert stats.chunks_embedded == first.chunks_embedded
    assert VectorStore(_paths(sample_repo).vectors).count() == first.chunks_embedded


def test_index_dir_self_ignores_and_status(sample_repo, config, embedder):
    assert index_status(sample_repo, config)["indexed"] is False
    _run(sample_repo, config, embedder)
    assert (sample_repo / ".coderag" / ".gitignore").read_text() == "*\n"
    status = index_status(sample_repo, config)
    assert status["indexed"] is True
    assert status["files"] == 6
    assert status["embedder"] == embedder.name
    assert status["languages"]["python"] == 1
