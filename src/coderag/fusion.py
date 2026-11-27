"""Reciprocal Rank Fusion (Cormack, Clarke and Buettcher, SIGIR 2009).

Each list contributes ``weight / (k + rank)`` for every document it contains. Only ranks are
used, so BM25 scores (unbounded) and cosine similarities (-1..1) can be fused without any
normalization. A document that is decent in both lists beats one that is first in a single
list, which is the behaviour you want when the two retrievers fail in different ways.
"""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists into one list of ``(id, score)``, best first.

    Ties are broken by the best rank the id reached in any list, then by id, so output is
    deterministic.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("need one weight per ranking")

    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        seen: set[str] = set()
        rank = 0
        for doc_id in ranking:
            if doc_id in seen:  # a list votes once per doc, and repeats don't use up a rank
                continue
            seen.add(doc_id)
            rank += 1
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
            best_rank[doc_id] = min(best_rank.get(doc_id, rank), rank)

    return sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], kv[0]))
