"""Data types shared by the indexer, the stores and the search layer."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

# Chunk kinds produced by the chunkers.
KINDS = ("function", "method", "class", "type", "module", "section", "text")


def make_chunk_id(path: str, start_line: int, end_line: int, symbol: str, text: str) -> str:
    h = hashlib.sha1(usedforsecurity=False)
    for part in (path, str(start_line), str(end_line), symbol, text):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:20]


@dataclass
class Chunk:
    path: str
    language: str
    kind: str
    symbol: str
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    text: str
    id: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            self.id = make_chunk_id(
                self.path, self.start_line, self.end_line, self.symbol, self.text
            )

    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1

    def embedding_text(self) -> str:
        """Text handed to the embedder and to BM25.

        A short header with the path and symbol goes first. Code bodies often never mention
        the file they live in, and queries like "the config loader" lean on that context.
        """
        header = f"{self.path}"
        if self.symbol:
            header += f" :: {self.kind} {self.symbol}"
        return f"{header}\n{self.text}"

    def metadata(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "language": self.language,
            "kind": self.kind,
            "symbol": self.symbol,
            "start_line": self.start_line,
            "end_line": self.end_line,
        }

    @classmethod
    def from_metadata(cls, chunk_id: str, text: str, meta: dict[str, Any]) -> Chunk:
        return cls(
            id=chunk_id,
            path=str(meta["path"]),
            language=str(meta["language"]),
            kind=str(meta["kind"]),
            symbol=str(meta.get("symbol") or ""),
            start_line=int(meta["start_line"]),
            end_line=int(meta["end_line"]),
            text=text,
        )


@dataclass
class SearchResult:
    chunk_id: str
    path: str
    language: str
    kind: str
    symbol: str
    start_line: int
    end_line: int
    score: float
    # Rank (1-based) of this chunk in each retriever that returned it, e.g.
    # {"vector": 3, "bm25": 1}. Useful for seeing why fusion put something on top.
    ranks: dict[str, int] = field(default_factory=dict)
    text: str | None = None

    @property
    def location(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        d = asdict(self)
        if not include_text:
            d.pop("text", None)
        return d
