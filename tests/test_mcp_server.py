import asyncio

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from coderag.embeddings import HashEmbedder
from coderag.mcp_server import TOOL_NAMES, CodeRagService, build_server


@pytest.fixture
def service(sample_repo, config):
    svc = CodeRagService(sample_repo, config, embedder=HashEmbedder(dim=config.embedding.dim))
    svc.reindex()
    return svc


def test_search_code_shape(service):
    out = service.search_code("get user by id", k=3)
    assert out["mode"] == "hybrid"
    assert out["count"] == len(out["results"]) <= 3
    first = out["results"][0]
    assert set(first) == {
        "chunk_id",
        "path",
        "language",
        "kind",
        "symbol",
        "start_line",
        "end_line",
        "score",
        "ranks",
        "text",
    }
    assert first["symbol"] == "UserStore.get_user_by_id"


def test_search_code_can_omit_code_and_clamps_k(service):
    out = service.search_code("user", k=500, include_code=False)
    assert out["count"] <= 50
    assert all("text" not in r for r in out["results"])


def test_search_code_filters(service):
    out = service.search_code("charge", language="go", kind="method")
    assert out["results"] and all(
        r["language"] == "go" and r["kind"] == "method" for r in out["results"]
    )


def test_get_chunk_shape_and_unknown_id(service):
    cid = service.search_code("cart total", k=1)["results"][0]["chunk_id"]
    chunk = service.get_chunk(cid)
    assert chunk["chunk_id"] == cid and "cartTotal" in chunk["text"]
    assert "score" not in chunk
    with pytest.raises(ValueError, match="no chunk"):
        service.get_chunk("missing")


def test_index_status_and_reindex(service, sample_repo):
    status = service.index_status()
    assert status["indexed"] and status["files"] == 6
    (sample_repo / "web" / "cart.js").write_text("function emptyCart() {}\n")
    stats = service.reindex()
    assert stats["files_changed"] == 1 and stats["chunks_embedded"] >= 1
    # The live searcher sees the new content right away.
    hits = service.search_code("empty cart", k=3, mode="bm25")["results"]
    assert hits[0]["symbol"] == "emptyCart"


def test_search_before_indexing_reports_how_to_fix(sample_repo, config):
    svc = CodeRagService(sample_repo, config, embedder=HashEmbedder(dim=8))
    server = build_server(svc)
    with pytest.raises(ToolError, match="coderag index"):
        asyncio.run(server.call_tool("search_code", {"query": "x"}))


def test_server_registers_tools_and_returns_structured_content(service):
    server = build_server(service)

    async def go():
        tools = {t.name: t for t in await server.list_tools()}
        result = await server.call_tool("search_code", {"query": "submit charge", "k": 2})
        return tools, result

    tools, result = asyncio.run(go())
    assert tuple(sorted(tools)) == tuple(sorted(TOOL_NAMES))
    assert "query" in tools["search_code"].input_schema["required"]
    assert result.structured_content["count"] == 2
    assert result.structured_content["results"][0]["symbol"] == "Processor.Submit"


def test_bad_mode_is_a_tool_error(service):
    server = build_server(service)
    with pytest.raises(ToolError, match="mode must be"):
        asyncio.run(server.call_tool("search_code", {"query": "x", "mode": "sparse"}))
