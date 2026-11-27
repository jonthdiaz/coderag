"""Embedding backends.

``OpenAICompatibleEmbedder`` calls ``POST {base_url}/embeddings`` and works with OpenAI,
Ollama (``http://localhost:11434/v1``), vLLM, LM Studio and anything else that speaks the
same request shape. ``HashEmbedder`` needs no model at all: it hashes code tokens and
character trigrams into a fixed-size vector. It is deterministic and fast, which makes it the
right choice for tests and CI, and a fair "fuzzy lexical" baseline in evals. It does not know
that "remove" and "delete" mean the same thing; a real model does.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from collections import Counter
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import httpx

from coderag.config import EmbeddingConfig
from coderag.tokenize import tokenize


@runtime_checkable
class Embedder(Protocol):
    @property
    def name(self) -> str:
        """Stable identity. If it changes, the index has to be rebuilt."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


class HashEmbedder:
    """Feature-hashed bag of code tokens and character trigrams."""

    def __init__(self, dim: int = 512, trigram_weight: float = 0.5) -> None:
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self.dim = dim
        self.trigram_weight = trigram_weight

    @property
    def name(self) -> str:
        return f"hash-v1-{self.dim}"

    def _features(self, text: str) -> Counter[str]:
        feats: Counter[str] = Counter()
        for tok in tokenize(text):
            feats["w:" + tok] += 1
            padded = f"^{tok}$"
            for i in range(len(padded) - 2):
                feats["g:" + padded[i : i + 3]] += 1
        return feats

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for feat, count in self._features(text).items():
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            weight = 1.0 if feat.startswith("w:") else self.trigram_weight
            vec[bucket] += sign * weight * (1.0 + math.log(count))
        return _l2_normalize(vec)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class EmbeddingError(RuntimeError):
    pass


class OpenAICompatibleEmbedder:
    _RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        batch_size: int = 32,
        timeout_s: float = 60.0,
        query_prefix: str = "",
        document_prefix: str = "",
        max_retries: int = 4,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.batch_size = max(1, batch_size)
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.max_retries = max_retries
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(timeout=timeout_s, headers=headers, transport=transport)

    @property
    def name(self) -> str:
        return f"openai:{self.model}@{self.base_url}"

    def _post(self, inputs: list[str]) -> list[list[float]]:
        url = f"{self.base_url}/embeddings"
        delay = 0.5
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(url, json={"model": self.model, "input": inputs})
            except httpx.TransportError as exc:
                if attempt == self.max_retries:
                    raise EmbeddingError(f"embedding request to {url} failed: {exc}") from exc
            else:
                if resp.status_code < 400:
                    return self._parse(resp.json(), len(inputs))
                if resp.status_code not in self._RETRY_STATUS or attempt == self.max_retries:
                    raise EmbeddingError(
                        f"embedding request to {url} returned {resp.status_code}: {resp.text[:300]}"
                    )
            time.sleep(delay)
            delay *= 2
        raise AssertionError("unreachable")

    @staticmethod
    def _parse(payload: dict, expected: int) -> list[list[float]]:
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != expected:
            raise EmbeddingError(f"expected {expected} embeddings, got {payload!r:.300}")
        # The spec says results come back with an index; don't trust the order.
        ordered = sorted(data, key=lambda d: d.get("index", 0))
        return [_l2_normalize([float(x) for x in d["embedding"]]) for d in ordered]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self.document_prefix + t for t in texts[i : i + self.batch_size]]
            out.extend(self._post(batch))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._post([self.query_prefix + text])[0]

    def close(self) -> None:
        self._client.close()


def make_embedder(cfg: EmbeddingConfig) -> Embedder:
    provider = cfg.provider.lower()
    if provider == "hash":
        return HashEmbedder(dim=cfg.dim)
    if provider in ("openai", "ollama", "vllm", "openai-compatible"):
        return OpenAICompatibleEmbedder(
            model=cfg.model,
            base_url=cfg.base_url,
            api_key=os.environ.get(cfg.api_key_env) if cfg.api_key_env else None,
            batch_size=cfg.batch_size,
            timeout_s=cfg.timeout_s,
            query_prefix=cfg.query_prefix,
            document_prefix=cfg.document_prefix,
        )
    raise ValueError(f"unknown embedding provider {cfg.provider!r} (expected 'hash' or 'openai')")
