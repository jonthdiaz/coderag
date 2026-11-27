import math
import textwrap

import pytest

from coderag.embeddings import HashEmbedder
from coderag.evals import Expected, aggregate, load_golden, run_eval, score_query
from coderag.evals.golden import GoldenFileError
from coderag.evals.metrics import dcg
from coderag.evals.runner import check_gate
from coderag.indexer import Indexer
from coderag.search import Searcher


def test_mrr_over_three_hand_worked_queries():
    exp = (Expected("a.py"),)
    q1 = score_query([("x.py", ""), ("a.py", "")], exp, k=10)  # first hit at rank 2
    q2 = score_query([("a.py", ""), ("x.py", "")], exp, k=10)  # rank 1
    q3 = score_query([("x.py", ""), ("y.py", "")], exp, k=10)  # miss
    assert [q.reciprocal_rank for q in (q1, q2, q3)] == [0.5, 1.0, 0.0]
    agg = aggregate([q1, q2, q3])
    assert agg["mrr"] == pytest.approx(0.5)
    assert agg["hit@1"] == pytest.approx(1 / 3)


def test_ndcg_hand_worked():
    # Two relevant items, found at ranks 1 and 3.
    exp = (Expected("a.py"), Expected("b.py"))
    s = score_query([("a.py", ""), ("x.py", ""), ("b.py", "")], exp, k=5)
    dcg_val = 1 / math.log2(2) + 1 / math.log2(4)  # 1.5
    idcg = 1 / math.log2(2) + 1 / math.log2(3)  # ~1.6309
    assert s.ndcg == pytest.approx(dcg_val / idcg)
    assert s.ndcg == pytest.approx(0.9197, abs=1e-4)
    assert s.recall == 1.0


def test_perfect_ranking_scores_one():
    exp = (Expected("a.py"), Expected("b.py"))
    s = score_query([("a.py", ""), ("b.py", "")], exp, k=10)
    assert (s.hit_at_1, s.recall, s.reciprocal_rank, s.ndcg) == (1.0, 1.0, 1.0, 1.0)


def test_same_file_twice_is_credited_once():
    s = score_query([("a.py", "f"), ("a.py", "g")], (Expected("a.py"), Expected("b.py")), k=10)
    assert s.recall == 0.5
    assert s.ndcg == pytest.approx(1 / dcg([1, 1]))


def test_file_granularity_ignores_symbols_and_dedupes_paths():
    exp = (Expected("a.py", "f"), Expected("a.py", "g"), Expected("b.py", "h"))
    results = [("a.py", "module"), ("b.py", "other")]
    sym = score_query(results, exp, k=10)
    assert sym.recall == 0.0 and sym.first_relevant_rank is None
    file = score_query(results, exp, k=10, granularity="file")
    assert file.recall == 1.0 and file.hit_at_1 == 1.0 and file.ndcg == pytest.approx(1.0)
    with pytest.raises(ValueError):
        score_query(results, exp, k=10, granularity="line")


def test_results_beyond_k_do_not_count():
    s = score_query([("x", ""), ("y", ""), ("a.py", "")], (Expected("a.py"),), k=2)
    assert s.reciprocal_rank == 0.0 and s.first_relevant_rank is None


def test_symbol_matching_accepts_qualified_names():
    exp = Expected("s.py", symbol="get")
    assert exp.matches("s.py", "get")
    assert exp.matches("s.py", "Store.get")
    assert not exp.matches("s.py", "Store.get_all")
    assert not exp.matches("t.py", "get")
    assert Expected("src/*.py").matches("src/a.py", "")


def test_load_golden_accepts_both_expected_forms(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text(
        textwrap.dedent(
            """\
            name: demo
            k: 5
            queries:
              - id: one
                query: find users
                expected:
                  - path: users/store.py
                    symbol: get_user_by_id
              - query: cart
                expected: web/cart.js
            """
        )
    )
    g = load_golden(p)
    assert g.name == "demo" and g.k == 5
    assert g.queries[0].expected == (Expected("users/store.py", "get_user_by_id"),)
    assert g.queries[1].id == "q02"
    assert g.queries[1].expected == (Expected("web/cart.js"),)


@pytest.mark.parametrize(
    "body",
    [
        "queries: nope\n",
        "queries:\n  - query: x\n",
        "queries:\n  - id: a\n    query: x\n    expected: a.py\n  - id: a\n    query: y\n"
        "    expected: b.py\n",
    ],
)
def test_load_golden_rejects_bad_files(tmp_path, body):
    p = tmp_path / "bad.yaml"
    p.write_text(body)
    with pytest.raises(GoldenFileError):
        load_golden(p)


@pytest.fixture
def golden_file(tmp_path):
    p = tmp_path / "golden.yaml"
    p.write_text(
        textwrap.dedent(
            """\
            name: sample
            queries:
              - id: user-lookup
                query: look up a user by id
                expected:
                  - path: users/store.py
                    symbol: get_user_by_id
              - id: charge
                query: submit a charge to the payment gateway
                expected:
                  - path: payments/charge.go
                    symbol: Submit
              - id: cart
                query: total price of items in the cart
                expected:
                  - path: web/cart.js
                    symbol: cartTotal
            """
        )
    )
    return p


def test_run_eval_compares_modes_and_gates(sample_repo, config, golden_file):
    emb = HashEmbedder(dim=config.embedding.dim)
    Indexer(sample_repo, config, embedder=emb).run()
    searcher = Searcher(sample_repo, config, embedder=emb)
    report = run_eval(searcher, load_golden(golden_file), ["vector", "bm25", "hybrid"], k=5)

    assert [m.mode for m in report.modes] == ["vector", "bm25", "hybrid"]
    hybrid = report.mode("hybrid")
    assert set(hybrid.per_query) == {"user-lookup", "charge", "cart"}
    assert hybrid.metrics["mrr"] > 0.5
    assert report.misses("hybrid") == []

    ok, value = check_gate(report, "hybrid", "mrr", 0.5)
    assert ok and value == hybrid.metrics["mrr"]
    assert check_gate(report, "hybrid", "mrr", 1.01)[0] is False

    data = report.to_dict()
    assert data["embedder"] == emb.name
    assert set(data["modes"]["bm25"]["metrics"]) == {"hit@1", "recall@k", "mrr", "ndcg@k"}
    md = report.to_markdown()
    assert md.splitlines()[0].startswith("| mode | hit@1 | recall@5 |")
    assert len(md.splitlines()) == 2 + 3


def test_run_eval_rejects_unknown_mode(sample_repo, config, golden_file):
    emb = HashEmbedder(dim=config.embedding.dim)
    Indexer(sample_repo, config, embedder=emb).run()
    with pytest.raises(ValueError):
        run_eval(Searcher(sample_repo, config, embedder=emb), load_golden(golden_file), ["dense"])
