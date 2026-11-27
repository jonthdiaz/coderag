import pytest

from coderag.fusion import reciprocal_rank_fusion


def test_doc_good_in_both_lists_beats_doc_top_in_one():
    vector = ["only_vec", "both", "x1", "x2"]
    bm25 = ["only_bm25", "both", "y1", "y2"]
    fused = [d for d, _ in reciprocal_rank_fusion([vector, bm25], k=60)]
    assert fused[0] == "both"
    assert set(fused[1:3]) == {"only_vec", "only_bm25"}


def test_scores_match_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b"]], k=10))
    assert fused["a"] == pytest.approx(1 / 11)
    assert fused["b"] == pytest.approx(1 / 12 + 1 / 11)


def test_small_k_favours_top_ranks():
    # With k=0, a single #1 (1/1) beats #2 + #3 in two lists (1/2 + 1/3).
    lists = [["top", "mid"], ["x", "other", "mid"]]
    assert reciprocal_rank_fusion(lists, k=0)[0][0] == "top"
    # With a large k the rank differences flatten out and agreement wins.
    assert reciprocal_rank_fusion(lists, k=1000)[0][0] == "mid"


def test_weights_and_duplicates():
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"], ["b"]], k=0, weights=[2.0, 1.0]))
    assert fused["a"] == pytest.approx(2.0)  # counted once despite the duplicate
    assert fused["b"] == pytest.approx(2.0 / 2 + 1.0)


def test_ties_are_deterministic():
    out1 = reciprocal_rank_fusion([["a", "b"], ["b", "a"]])
    out2 = reciprocal_rank_fusion([["b", "a"], ["a", "b"]])
    assert out1 == out2


def test_bad_arguments():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=-1)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])
