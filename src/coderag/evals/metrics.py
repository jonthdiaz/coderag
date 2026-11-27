"""Ranking metrics with binary relevance.

For a ranked list of (path, symbol) results and a set of expected items:

* ``hit@1``: 1 if the first result is relevant.
* ``recall@k``: share of expected items found in the top k.
* ``MRR``: 1 / rank of the first relevant result (0 if none in the top k), averaged.
* ``nDCG@k``: DCG with gain 1 for each result that matches a not-yet-credited expected item,
  divided by the DCG of a perfect ranking, ``sum(1 / log2(i + 1))`` for
  ``i = 1..min(k, |expected|)``.

Scoring is per symbol by default. With ``granularity="file"`` symbols are ignored and each
expected path counts once, which answers "did search land in the right file".
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from coderag.evals.golden import Expected

METRICS = ("hit@1", "recall@k", "mrr", "ndcg@k")
GRANULARITIES = ("symbol", "file")


@dataclass
class QueryScore:
    hit_at_1: float
    recall: float
    reciprocal_rank: float
    ndcg: float
    first_relevant_rank: int | None

    def to_dict(self) -> dict:
        return asdict(self)


def relevance(results: Sequence[tuple[str, str]], expected: Sequence[Expected]) -> list[int]:
    """1/0 per result. An expected item is credited to the first result that matches it."""
    credited: set[int] = set()
    gains = []
    for path, symbol in results:
        gain = 0
        for i, exp in enumerate(expected):
            if i not in credited and exp.matches(path, symbol):
                credited.add(i)
                gain = 1
                break
        gains.append(gain)
    return gains


def dcg(gains: Sequence[int]) -> float:
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def to_file_level(expected: Sequence[Expected]) -> tuple[Expected, ...]:
    return tuple(Expected(path) for path in dict.fromkeys(e.path for e in expected))


def score_query(
    results: Sequence[tuple[str, str]],
    expected: Sequence[Expected],
    k: int,
    granularity: str = "symbol",
) -> QueryScore:
    if not expected:
        raise ValueError("a query needs at least one expected item")
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {GRANULARITIES}")
    if granularity == "file":
        expected = to_file_level(expected)
    top = list(results[:k])
    gains = relevance(top, expected)
    first = next((i for i, g in enumerate(gains, start=1) if g), None)
    ideal = dcg([1] * min(k, len(expected)))
    return QueryScore(
        hit_at_1=float(bool(gains and gains[0])),
        recall=sum(gains) / len(expected),
        reciprocal_rank=1.0 / first if first else 0.0,
        ndcg=dcg(gains) / ideal if ideal else 0.0,
        first_relevant_rank=first,
    )


def aggregate(scores: Sequence[QueryScore]) -> dict[str, float]:
    if not scores:
        return dict.fromkeys(METRICS, 0.0)
    n = len(scores)
    return {
        "hit@1": sum(s.hit_at_1 for s in scores) / n,
        "recall@k": sum(s.recall for s in scores) / n,
        "mrr": sum(s.reciprocal_rank for s in scores) / n,
        "ndcg@k": sum(s.ndcg for s in scores) / n,
    }
