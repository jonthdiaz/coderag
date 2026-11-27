import pytest

from coderag.embeddings import HashEmbedder
from coderag.indexer import Indexer
from coderag.search import (
    Filters,
    IndexNotFound,
    Searcher,
    apply_priors,
    demote,
    path_matches,
)


@pytest.fixture
def searcher(sample_repo, config):
    emb = HashEmbedder(dim=config.embedding.dim)
    Indexer(sample_repo, config, embedder=emb).run()
    return Searcher(sample_repo, config, embedder=emb)


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_each_mode_finds_the_obvious_match(searcher, mode):
    results = searcher.search("get user by id", k=5, mode=mode)
    symbols = [r.symbol for r in results]
    assert "UserStore.get_user_by_id" in symbols[:2]


def test_hybrid_reports_ranks_from_both_retrievers(searcher):
    top = searcher.search("submit charge to the gateway", k=3, mode="hybrid")[0]
    assert top.symbol == "Processor.Submit"
    assert set(top.ranks) == {"vector", "bm25"}


def test_results_carry_location_and_text(searcher):
    r = searcher.search("normalize email", k=1, mode="bm25")[0]
    assert r.path == "users/store.py"
    assert r.location == f"users/store.py:{r.start_line}-{r.end_line}"
    assert "def normalize_email" in r.text
    no_text = searcher.search("normalize email", k=1, include_text=False)[0]
    assert no_text.text is None


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_language_kind_and_path_filters(searcher, mode):
    q = "user charge"
    go = searcher.search(q, k=10, mode=mode, filters=Filters(language="go"))
    assert go and {r.language for r in go} == {"go"}
    methods = searcher.search(q, k=10, mode=mode, filters=Filters(kind="method"))
    assert methods and {r.kind for r in methods} == {"method"}
    web = searcher.search(q, k=10, mode=mode, filters=Filters(path_glob="web/**"))
    assert web and all(r.path.startswith("web/") for r in web)


def test_unknown_mode_and_empty_query(searcher):
    with pytest.raises(ValueError):
        searcher.search("x", mode="sparse")
    assert searcher.search("   ") == []


def test_get_chunk_roundtrip(searcher):
    hit = searcher.search("cart total", k=1)[0]
    chunk = searcher.get_chunk(hit.chunk_id)
    assert chunk is not None and chunk.text == hit.text
    assert searcher.get_chunk("does-not-exist") is None


def test_missing_index_is_a_clear_error(tmp_path, config):
    with pytest.raises(IndexNotFound, match="coderag index"):
        Searcher(tmp_path, config, embedder=HashEmbedder(dim=8))


def test_embedder_mismatch_is_detected(sample_repo, config):
    Indexer(sample_repo, config, embedder=HashEmbedder(dim=64)).run()
    with pytest.raises(IndexNotFound, match="re-run"):
        Searcher(sample_repo, config, embedder=HashEmbedder(dim=32))


def test_rerank_without_model_falls_back(searcher, monkeypatch):
    from coderag import search as search_mod
    from coderag.rerank import RerankUnavailable

    def boom(*_a, **_k):
        raise RerankUnavailable("not installed")

    monkeypatch.setattr(search_mod, "FlashRankReranker", boom)
    plain = searcher.search("cart total", k=3, rerank=False)
    reranked = searcher.search("cart total", k=3, rerank=True)
    assert [r.chunk_id for r in reranked] == [r.chunk_id for r in plain]


def test_rerank_reorders_with_a_fake_cross_encoder(searcher, monkeypatch):
    from coderag import search as search_mod

    class Reverse:
        def __init__(self, *_a, **_k):
            pass

        def rerank(self, query, docs):
            return [(cid, float(i)) for i, (cid, _t) in enumerate(docs)][::-1]

    monkeypatch.setattr(search_mod, "FlashRankReranker", Reverse)
    plain = searcher.search("user", k=3, rerank=False)
    reranked = searcher.search("user", k=3, rerank=True)
    assert [r.chunk_id for r in reranked] != [r.chunk_id for r in plain]


def test_path_glob_matching():
    assert path_matches("src/a/b.py", "src/**")
    assert path_matches("src/b.py", "src/**/b.py")
    assert path_matches("pkg/x.go", "*.go")
    assert not path_matches("docs/x.md", "src/**")


def test_priors_reorder_and_keep_negative_scores_down():
    scored = [("t", 1.0), ("impl", 0.8), ("neg", -0.1), ("neg_test", -0.2)]
    weights = {"t": 0.5, "neg_test": 0.5}
    out = apply_priors(scored, lambda cid: weights.get(cid, 1.0))
    assert [cid for cid, _ in out] == ["impl", "t", "neg", "neg_test"]
    assert dict(out)["t"] == pytest.approx(0.5)
    assert demote(-0.2, 0.5) < -0.2
    assert apply_priors(scored, lambda _cid: 1.0) == scored


def test_tests_rank_below_implementation_unless_asked_for(sample_repo, config):
    (sample_repo / "tests").mkdir()
    (sample_repo / "tests" / "test_store.py").write_text(
        "def test_normalize_email():\n    assert normalize_email(' A@B.C ') == 'a@b.c'\n"
    )
    emb = HashEmbedder(dim=config.embedding.dim)
    Indexer(sample_repo, config, embedder=emb).run()

    config.search.test_weight = 1.0
    plain = Searcher(sample_repo, config, embedder=emb).search("normalize email", k=2, mode="bm25")
    assert plain[0].path == "tests/test_store.py"  # short chunk, two mentions: BM25 loves it

    config.search.test_weight = 0.5
    s = Searcher(sample_repo, config, embedder=emb)
    assert s.search("normalize email", k=2, mode="bm25")[0].path == "users/store.py"
    asked = s.search("test normalize email", k=2, mode="bm25")
    assert asked[0].path == "tests/test_store.py"


def test_prose_ranks_below_code_unless_docs_are_asked_for(sample_repo, config):
    (sample_repo / "docs" / "users.md").write_text(
        "# Normalize email\n\nnormalize_email: normalize the email (lowercase the email).\n"
    )
    emb = HashEmbedder(dim=config.embedding.dim)
    Indexer(sample_repo, config, embedder=emb).run()

    config.search.doc_weight = 1.0
    plain = Searcher(sample_repo, config, embedder=emb).search("normalize email", k=2, mode="bm25")
    assert plain[0].path == "docs/users.md"

    config.search.doc_weight = 0.5
    s = Searcher(sample_repo, config, embedder=emb)
    assert s.search("normalize email", k=2, mode="bm25")[0].path == "users/store.py"
    assert s.search("docs normalize email", k=2, mode="bm25")[0].path == "docs/users.md"
