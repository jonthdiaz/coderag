"""MCP server exposing code search over one repository.

Tools:

* ``search_code``: hybrid/vector/BM25 search with optional filters.
* ``get_chunk``: full text and location of a chunk returned by ``search_code``.
* ``index_status``: what is indexed, when, and with which embedder.
* ``reindex``: incremental (or full) re-index of the repository.

The tool logic lives in ``CodeRagService`` so it can be tested without a transport. Over
stdio, nothing may be written to stdout except protocol messages, so logs go to stderr.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from coderag import __version__
from coderag.config import Config
from coderag.embeddings import Embedder, make_embedder
from coderag.indexer import Indexer, index_status
from coderag.search import MODES, Filters, IndexNotFound, Searcher

log = logging.getLogger(__name__)

TOOL_NAMES = ("search_code", "get_chunk", "index_status", "reindex")
MAX_K = 50


class CodeRagService:
    def __init__(self, repo_root: Path, cfg: Config, embedder: Embedder | None = None) -> None:
        self.repo_root = repo_root.resolve()
        self.cfg = cfg
        self.embedder = embedder or make_embedder(cfg.embedding)
        self._searcher: Searcher | None = None
        self._lock = threading.Lock()

    def _get_searcher(self) -> Searcher:
        if self._searcher is None:
            self._searcher = Searcher(self.repo_root, self.cfg, embedder=self.embedder)
        return self._searcher

    def search_code(
        self,
        query: str,
        k: int = 10,
        mode: str = "hybrid",
        language: str | None = None,
        path_glob: str | None = None,
        kind: str | None = None,
        include_code: bool = True,
    ) -> dict[str, Any]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        k = max(1, min(int(k), MAX_K))
        filters = Filters(language=language or None, kind=kind or None, path_glob=path_glob or None)
        with self._lock:
            results = self._get_searcher().search(
                query, k=k, mode=mode, filters=filters, include_text=include_code
            )
        return {
            "query": query,
            "mode": mode,
            "count": len(results),
            "results": [r.to_dict(include_text=include_code) for r in results],
        }

    def get_chunk(self, chunk_id: str) -> dict[str, Any]:
        with self._lock:
            chunk = self._get_searcher().get_chunk(chunk_id)
        if chunk is None:
            raise ValueError(f"no chunk with id {chunk_id!r}; ids come from search_code results")
        d = chunk.to_dict()
        d.pop("score", None)
        d.pop("ranks", None)
        return d

    def index_status(self) -> dict[str, Any]:
        return index_status(self.repo_root, self.cfg)

    def reindex(self, full: bool = False) -> dict[str, Any]:
        with self._lock:
            stats = Indexer(self.repo_root, self.cfg, embedder=self.embedder).run(full=full)
            if self._searcher is not None:
                self._searcher.reload()
        return stats.to_dict()


def _guarded(fn: Callable[..., dict[str, Any]], *args: Any) -> dict[str, Any]:
    """Report expected failures to the model as tool errors instead of opaque crashes."""
    try:
        return fn(*args)
    except (ValueError, IndexNotFound) as exc:
        raise ToolError(str(exc)) from exc


def build_server(service: CodeRagService) -> MCPServer:
    server = MCPServer(
        name="coderag",
        version=__version__,
        instructions=(
            f"Code search over the repository at {service.repo_root}. Start with search_code; "
            "results include path, line range, symbol and the chunk text. Use get_chunk to "
            "re-read a result by id. Call reindex after large edits."
        ),
    )

    @server.tool(name="search_code")
    def search_code(
        query: str,
        k: int = 10,
        mode: str = "hybrid",
        language: str | None = None,
        path_glob: str | None = None,
        kind: str | None = None,
        include_code: bool = True,
    ) -> dict[str, Any]:
        """Find code in the indexed repository by keyword or by meaning.

        Use this first to locate where something is implemented. Read-only.

        Args:
            query: what to look for, either an identifier ("parseConfig") or a
                plain-language question ("where do settings get loaded").
            k: number of results to return, 1 to 50 (default 10).
            mode: "hybrid" (default, BM25 and vector rankings fused with RRF),
                "vector" for paraphrased questions, or "bm25" for exact names.
            language: only return chunks in this language, e.g. python, go,
                typescript, javascript, markdown.
            path_glob: only return chunks whose path matches, e.g. "src/**" or "*.go".
            kind: only return this chunk kind: function, method, class, type,
                module, section or text.
            include_code: include each chunk's text (default true); set false for
                a short list of locations.

        Returns:
            {query, mode, count, results}. Each result has chunk_id, path,
            language, kind, symbol, start_line, end_line, score, ranks (position
            in each retriever before fusion) and text. Pass chunk_id to get_chunk
            to re-read a hit. Fails if the repository has not been indexed yet;
            call reindex first.
        """
        return _guarded(
            service.search_code, query, k, mode, language, path_glob, kind, include_code
        )

    @server.tool(name="get_chunk")
    def get_chunk(chunk_id: str) -> dict[str, Any]:
        """Return the full text, path and line range for a chunk id from search_code."""
        return _guarded(service.get_chunk, chunk_id)

    @server.tool(name="index_status")
    def status() -> dict[str, Any]:
        """Report indexed file and chunk counts, languages, embedder and last index time."""
        return _guarded(service.index_status)

    @server.tool(name="reindex")
    def reindex(full: bool = False) -> dict[str, Any]:
        """Re-index the repository. Incremental by default; full=true rebuilds everything."""
        return _guarded(service.reindex, full)

    return server


def serve(
    repo_root: Path,
    cfg: Config,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
    index_on_start: bool = True,
) -> None:
    service = CodeRagService(repo_root, cfg)
    if index_on_start:
        stats = service.reindex()
        log.info("index ready: %s", stats)
    else:
        try:
            service._get_searcher()
        except IndexNotFound as exc:
            log.warning("%s", exc)
    server = build_server(service)
    if transport == "stdio":
        server.run("stdio")
    elif transport == "streamable-http":
        server.run("streamable-http", host=host, port=port)
    else:
        raise ValueError(f"unsupported transport {transport!r}")
