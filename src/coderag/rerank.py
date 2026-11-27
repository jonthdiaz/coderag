"""Optional cross-encoder reranking with FlashRank (``pip install coderag[rerank]``).

FlashRank runs small ONNX cross-encoders on CPU. The first use downloads the model into
``<index dir>/models``. If the package or the model is unavailable, search carries on with
the fused ranking and logs a warning.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

log = logging.getLogger(__name__)


class RerankUnavailable(RuntimeError):
    pass


class FlashRankReranker:
    def __init__(self, model: str, cache_dir: Path, max_chars: int = 2000) -> None:
        try:
            from flashrank import Ranker
        except ImportError as exc:
            raise RerankUnavailable(
                "reranking needs the optional dependency: pip install 'coderag[rerank]'"
            ) from exc
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._ranker = Ranker(model_name=model, cache_dir=str(cache_dir))
        except Exception as exc:  # download or ONNX load failure
            raise RerankUnavailable(f"could not load rerank model {model!r}: {exc}") from exc
        self.max_chars = max_chars

    def rerank(self, query: str, docs: Sequence[tuple[str, str]]) -> list[tuple[str, float]]:
        """``docs`` is ``[(id, text), ...]``; returns ``[(id, score), ...]`` best first."""
        from flashrank import RerankRequest

        passages = [{"id": i, "text": t[: self.max_chars]} for i, t in docs]
        results = self._ranker.rerank(RerankRequest(query=query, passages=passages))
        return [(r["id"], float(r["score"])) for r in results]
