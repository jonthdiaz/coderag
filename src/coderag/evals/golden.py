"""Golden query files.

```yaml
name: my-repo
k: 10
queries:
  - id: config-env
    query: how are environment variables applied on top of the config file
    expected:
      - path: src/app/config.py
        symbol: load_config      # optional; matches "load_config" or "Class.load_config"
  - query: retry policy for webhooks
    expected: [src/app/webhooks.py]   # bare strings are paths
```

A result counts as relevant when its path equals an expected path (or matches it as a glob)
and, if a symbol is given, the chunk's symbol is that name or ends with ``.<name>``. Each
expected item is credited at most once, so five chunks from the same file don't inflate
recall.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class GoldenFileError(ValueError):
    pass


@dataclass(frozen=True)
class Expected:
    path: str
    symbol: str | None = None

    def matches(self, path: str, symbol: str) -> bool:
        if path != self.path and not fnmatch.fnmatchcase(path, self.path):
            return False
        if self.symbol is None:
            return True
        return symbol == self.symbol or symbol.endswith("." + self.symbol)


@dataclass(frozen=True)
class GoldenQuery:
    id: str
    query: str
    expected: tuple[Expected, ...]
    tags: tuple[str, ...] = ()


@dataclass
class GoldenSet:
    name: str
    queries: list[GoldenQuery]
    k: int = 10
    source: Path | None = field(default=None, compare=False)


def _parse_expected(raw: Any, where: str) -> Expected:
    if isinstance(raw, str):
        return Expected(path=raw)
    if isinstance(raw, dict) and isinstance(raw.get("path"), str):
        symbol = raw.get("symbol")
        if symbol is not None and not isinstance(symbol, str):
            raise GoldenFileError(f"{where}: symbol must be a string")
        return Expected(path=raw["path"], symbol=symbol)
    raise GoldenFileError(f"{where}: expected a path string or {{path, symbol}} mapping")


def load_golden(path: Path) -> GoldenSet:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise GoldenFileError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("queries"), list):
        raise GoldenFileError(f"{path}: top level must be a mapping with a 'queries' list")

    queries: list[GoldenQuery] = []
    seen: set[str] = set()
    for n, item in enumerate(data["queries"], start=1):
        where = f"{path}: query #{n}"
        if not isinstance(item, dict) or not str(item.get("query", "")).strip():
            raise GoldenFileError(f"{where}: missing 'query'")
        raw_expected = item.get("expected")
        if isinstance(raw_expected, (str, dict)):
            raw_expected = [raw_expected]
        if not raw_expected:
            raise GoldenFileError(f"{where}: needs at least one expected result")
        qid = str(item.get("id") or f"q{n:02d}")
        if qid in seen:
            raise GoldenFileError(f"{where}: duplicate id {qid!r}")
        seen.add(qid)
        queries.append(
            GoldenQuery(
                id=qid,
                query=str(item["query"]).strip(),
                expected=tuple(_parse_expected(e, where) for e in raw_expected),
                tags=tuple(str(t) for t in item.get("tags", [])),
            )
        )
    return GoldenSet(
        name=str(data.get("name") or path.stem),
        queries=queries,
        k=int(data.get("k", 10)),
        source=path,
    )
