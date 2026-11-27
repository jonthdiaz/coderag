"""Run a golden set through one or more search modes and report the numbers."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from coderag.evals.golden import GoldenSet
from coderag.evals.metrics import METRICS, QueryScore, aggregate, score_query
from coderag.search import Searcher

# "hybrid+rerank" runs hybrid search followed by the cross-encoder.
EVAL_MODES = ("vector", "bm25", "hybrid", "hybrid+rerank")


@dataclass
class ModeResult:
    mode: str
    metrics: dict[str, float]
    per_query: dict[str, QueryScore]
    latency_ms_p50: float
    latency_ms_max: float


@dataclass
class EvalReport:
    golden: str
    k: int
    embedder: str
    granularity: str = "symbol"
    modes: list[ModeResult] = field(default_factory=list)

    def mode(self, name: str) -> ModeResult:
        for m in self.modes:
            if m.mode == name:
                return m
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "golden": self.golden,
            "k": self.k,
            "embedder": self.embedder,
            "granularity": self.granularity,
            "modes": {
                m.mode: {
                    "metrics": {key: round(v, 4) for key, v in m.metrics.items()},
                    "latency_ms": {"p50": m.latency_ms_p50, "max": m.latency_ms_max},
                    "queries": {qid: s.to_dict() for qid, s in m.per_query.items()},
                }
                for m in self.modes
            },
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_markdown(self) -> str:
        k = self.k
        header = f"| mode | hit@1 | recall@{k} | MRR | nDCG@{k} | p50 ms |"
        lines = [header, "|---|---:|---:|---:|---:|---:|"]
        for m in self.modes:
            v = m.metrics
            lines.append(
                f"| {m.mode} | {v['hit@1']:.3f} | {v['recall@k']:.3f} | {v['mrr']:.3f} | "
                f"{v['ndcg@k']:.3f} | {m.latency_ms_p50:.1f} |"
            )
        return "\n".join(lines)

    def misses(self, mode: str) -> list[str]:
        """Query ids with no relevant result in the top k."""
        return [q for q, s in self.mode(mode).per_query.items() if s.first_relevant_rank is None]


def run_eval(
    searcher: Searcher,
    golden: GoldenSet,
    modes: list[str],
    k: int | None = None,
    granularity: str = "symbol",
) -> EvalReport:
    k = k or golden.k
    report = EvalReport(
        golden=golden.name, k=k, embedder=searcher.embedder.name, granularity=granularity
    )
    for mode in modes:
        if mode not in EVAL_MODES:
            raise ValueError(f"unknown eval mode {mode!r}; choose from {EVAL_MODES}")
        base, rerank = (mode.split("+")[0], True) if "+" in mode else (mode, False)
        per_query: dict[str, QueryScore] = {}
        latencies: list[float] = []
        for q in golden.queries:
            t0 = time.perf_counter()
            hits = searcher.search(q.query, k=k, mode=base, rerank=rerank, include_text=False)
            latencies.append((time.perf_counter() - t0) * 1000)
            per_query[q.id] = score_query(
                [(h.path, h.symbol) for h in hits], q.expected, k, granularity
            )
        latencies.sort()
        report.modes.append(
            ModeResult(
                mode=mode,
                metrics=aggregate(list(per_query.values())),
                per_query=per_query,
                latency_ms_p50=round(latencies[len(latencies) // 2], 2) if latencies else 0.0,
                latency_ms_max=round(latencies[-1], 2) if latencies else 0.0,
            )
        )
    return report


def check_gate(report: EvalReport, mode: str, metric: str, threshold: float) -> tuple[bool, float]:
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")
    value = report.mode(mode).metrics[metric]
    return value >= threshold, value
