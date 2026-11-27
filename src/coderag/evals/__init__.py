"""Retrieval evaluation against a file of golden queries."""

from coderag.evals.golden import Expected, GoldenQuery, GoldenSet, load_golden
from coderag.evals.metrics import QueryScore, aggregate, score_query
from coderag.evals.runner import EvalReport, run_eval

__all__ = [
    "EvalReport",
    "Expected",
    "GoldenQuery",
    "GoldenSet",
    "QueryScore",
    "aggregate",
    "load_golden",
    "run_eval",
    "score_query",
]
