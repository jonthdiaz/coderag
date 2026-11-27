import json
import math

import httpx
import pytest

from coderag.config import EmbeddingConfig
from coderag.embeddings import (
    EmbeddingError,
    HashEmbedder,
    OpenAICompatibleEmbedder,
    make_embedder,
)


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hash_embedder_is_deterministic_and_normalized():
    e = HashEmbedder(dim=64)
    v1 = e.embed_query("load the config file")
    v2 = e.embed_documents(["load the config file"])[0]
    assert v1 == v2
    assert len(v1) == 64
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-9)


def test_hash_embedder_similarity_follows_shared_terms():
    e = HashEmbedder(dim=512)
    q = e.embed_query("get user by id")
    related = e.embed_query("def get_user_by_id(self, user_id): ...")
    unrelated = e.embed_query("render the shopping cart total with tax")
    assert _cos(q, related) > _cos(q, unrelated)


def test_hash_embedder_name_encodes_dim():
    assert HashEmbedder(dim=128).name != HashEmbedder(dim=256).name


def _mock(handler):
    return httpx.MockTransport(handler)


def test_openai_embedder_batches_prefixes_and_reorders():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        assert request.url.path == "/v1/embeddings"
        assert request.headers["authorization"] == "Bearer sk-test"
        # Return the data out of order to make sure the client sorts by index.
        data = [
            {"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(body["input"])
        ]
        return httpx.Response(200, json={"data": list(reversed(data))})

    e = OpenAICompatibleEmbedder(
        model="m",
        base_url="http://embed.test/v1/",
        api_key="sk-test",
        batch_size=2,
        document_prefix="doc: ",
        query_prefix="q: ",
        transport=_mock(handler),
    )
    vecs = e.embed_documents(["a", "bbb", "cc"])
    assert [c["input"] for c in calls] == [["doc: a", "doc: bbb"], ["doc: cc"]]
    assert all(c["model"] == "m" for c in calls)
    # First vector came from "doc: a" (len 6); normalized so compare direction.
    assert vecs[0][0] / vecs[0][1] == pytest.approx(6.0)
    e.embed_query("x")
    assert calls[-1]["input"] == ["q: x"]


def test_openai_embedder_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("coderag.embeddings.time.sleep", lambda _s: None)
    responses = iter([httpx.Response(503), httpx.Response(429)])

    def handler(request):
        try:
            return next(responses)
        except StopIteration:
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    e = OpenAICompatibleEmbedder(model="m", base_url="http://e.test", transport=_mock(handler))
    assert e.embed_query("hi") == [1.0, 0.0]


def test_openai_embedder_does_not_retry_client_errors(monkeypatch):
    monkeypatch.setattr("coderag.embeddings.time.sleep", lambda _s: None)
    hits = []

    def handler(request):
        hits.append(1)
        return httpx.Response(400, text="bad model")

    e = OpenAICompatibleEmbedder(model="m", base_url="http://e.test", transport=_mock(handler))
    with pytest.raises(EmbeddingError, match="400"):
        e.embed_query("hi")
    assert len(hits) == 1


def test_make_embedder():
    assert isinstance(make_embedder(EmbeddingConfig(provider="hash", dim=32)), HashEmbedder)
    assert isinstance(make_embedder(EmbeddingConfig(provider="ollama")), OpenAICompatibleEmbedder)
    with pytest.raises(ValueError):
        make_embedder(EmbeddingConfig(provider="nope"))
