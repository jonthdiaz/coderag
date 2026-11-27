"""Configuration: defaults, then ``coderag.toml`` in the repo root, then ``CODERAG_*`` env vars.

Every field can be overridden from the environment as ``CODERAG_<SECTION>_<FIELD>``, for
example ``CODERAG_EMBEDDING_PROVIDER=openai`` or ``CODERAG_SEARCH_RRF_K=30``.
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

CONFIG_FILENAME = "coderag.toml"


@dataclass
class IndexConfig:
    dir: str = ".coderag"
    max_file_bytes: int = 512_000
    exclude: list[str] = field(default_factory=list)
    respect_gitignore: bool = True


@dataclass
class ChunkingConfig:
    # AST nodes longer than this are split into overlapping line windows.
    max_lines: int = 120
    # Window size and overlap for files without a structural chunker.
    window_lines: int = 60
    overlap_lines: int = 10


@dataclass
class EmbeddingConfig:
    # "hash" works offline and needs nothing installed. "openai" talks to any
    # OpenAI-compatible /embeddings endpoint (OpenAI, Ollama, vLLM, LM Studio, ...).
    provider: str = "hash"
    model: str = "nomic-embed-text"
    base_url: str = "http://localhost:11434/v1"
    api_key_env: str = "CODERAG_API_KEY"
    dim: int = 512
    batch_size: int = 32
    timeout_s: float = 60.0
    # Some embedding models expect task prefixes (nomic: "search_query: ").
    query_prefix: str = ""
    document_prefix: str = ""


@dataclass
class SearchConfig:
    mode: str = "hybrid"
    k: int = 10
    rrf_k: int = 60
    # How many candidates each retriever contributes before fusion.
    candidates: int = 50
    rerank: bool = False
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    # Test files repeat the identifiers of the code they test in short chunks, so they tend
    # to outrank the implementation. Their scores are multiplied by this factor (1.0 turns
    # the demotion off). Queries that mention "test" are left alone.
    test_weight: float = 0.5
    # Same idea for prose (Markdown, reST, plain text): a README paragraph that describes a
    # function shares its vocabulary and often outranks it. 1.0 disables.
    doc_weight: float = 0.5
    test_patterns: list[str] = field(
        default_factory=lambda: [
            "tests/",
            "test/",
            "__tests__/",
            "test_*.py",
            "*_test.py",
            "*_test.go",
            "*.test.ts",
            "*.test.tsx",
            "*.test.js",
            "*.spec.ts",
            "*.spec.js",
            "conftest.py",
        ]
    )


@dataclass
class Config:
    index: IndexConfig = field(default_factory=IndexConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    search: SearchConfig = field(default_factory=SearchConfig)

    def index_path(self, repo_root: Path) -> Path:
        p = Path(self.index.dir)
        return p if p.is_absolute() else repo_root / p


class ConfigError(ValueError):
    pass


def _coerce(value: str, typ: Any) -> Any:
    if typ is bool:
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
        raise ConfigError(f"not a boolean: {value!r}")
    if typ is int:
        return int(value)
    if typ is float:
        return float(value)
    if typ == list[str]:
        return [v.strip() for v in value.split(",") if v.strip()]
    return value


def _apply(section_obj: Any, section_name: str, values: Mapping[str, Any]) -> None:
    hints = get_type_hints(type(section_obj))
    for key, val in values.items():
        if key not in hints:
            raise ConfigError(f"unknown config key [{section_name}].{key}")
        setattr(section_obj, key, val)


def load_config(
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    path: Path | None = None,
) -> Config:
    """Build a Config for ``repo_root``.

    ``path`` points at an explicit TOML file; otherwise ``<repo_root>/coderag.toml`` is used
    when it exists. ``env`` defaults to ``os.environ`` and is injectable for tests.
    """
    cfg = Config()
    env = os.environ if env is None else env

    toml_path = path
    if toml_path is None and repo_root is not None:
        candidate = repo_root / CONFIG_FILENAME
        toml_path = candidate if candidate.is_file() else None
    if toml_path is not None:
        with open(toml_path, "rb") as fh:
            data = tomllib.load(fh)
        for section_name, values in data.items():
            if not hasattr(cfg, section_name) or not isinstance(values, dict):
                raise ConfigError(f"unknown config section [{section_name}]")
            _apply(getattr(cfg, section_name), section_name, values)

    for f in dataclasses.fields(cfg):
        section_obj = getattr(cfg, f.name)
        hints = get_type_hints(type(section_obj))
        for key, typ in hints.items():
            env_key = f"CODERAG_{f.name}_{key}".upper()
            if env_key in env:
                try:
                    setattr(section_obj, key, _coerce(env[env_key], typ))
                except ValueError as exc:
                    raise ConfigError(f"{env_key}: {exc}") from exc

    if cfg.search.mode not in {"vector", "bm25", "hybrid"}:
        raise ConfigError(f"search.mode must be vector, bm25 or hybrid, got {cfg.search.mode!r}")
    return cfg
