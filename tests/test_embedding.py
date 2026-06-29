"""Verifies the hosted boundary's behavior without a real key, by driving the
HTTP layer with httpx.MockTransport. Local model is exercised separately (it
downloads weights) to keep this suite fast and deterministic."""

import json

import httpx
import pytest

from freshet.config import EmbeddingConfig
from freshet.embedding import CohereEmbedder, LocalEmbedder, select_embedder
from freshet.embedding.base import EmbeddingUnavailable


def _v2(n: int, dim: int = 4) -> dict:
    return {"embeddings": {"float": [[0.1] * dim for _ in range(n)]}}


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_success_no_retries():
    def handler(request):
        body = json.loads(request.content)
        assert body["input_type"] == "search_document"
        return httpx.Response(200, json=_v2(len(body["texts"])))

    emb = CohereEmbedder("key", client=_client(handler), sleep=lambda _: None)
    res = emb.embed_documents(["a", "b"])
    assert len(res.vectors) == 2 and res.dim == 4
    assert res.retries == 0 and res.http_status == 200 and res.provider == "cohere"


def test_asymmetric_query_input_type():
    seen = {}

    def handler(request):
        seen["input_type"] = json.loads(request.content)["input_type"]
        return httpx.Response(200, json=_v2(1))

    CohereEmbedder("key", client=_client(handler), sleep=lambda _: None).embed_query("hi")
    assert seen["input_type"] == "search_query"


def test_retries_then_succeeds_on_429():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429, json={"m": "slow down"}) if calls["n"] == 1 else httpx.Response(200, json=_v2(1))

    res = CohereEmbedder("key", client=_client(handler), sleep=lambda _: None, max_retries=3).embed_query("hi")
    assert res.retries == 1 and calls["n"] == 2


def test_exhausts_retries_on_persistent_5xx():
    emb = CohereEmbedder("key", client=_client(lambda r: httpx.Response(503, text="down")),
                         sleep=lambda _: None, max_retries=2)
    with pytest.raises(EmbeddingUnavailable):
        emb.embed_documents(["a"])


def test_bad_key_is_not_retried():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(401, text="invalid api token")

    emb = CohereEmbedder("bad", client=_client(handler), sleep=lambda _: None, max_retries=5)
    with pytest.raises(EmbeddingUnavailable):
        emb.embed_query("hi")
    assert calls["n"] == 1  # 401 is non-retryable


def test_healthcheck_true_and_false():
    assert CohereEmbedder("key", client=_client(lambda r: httpx.Response(200, json=_v2(1))),
                          sleep=lambda _: None).healthcheck() is True
    assert CohereEmbedder("key", client=_client(lambda r: httpx.Response(500, text="x")),
                          sleep=lambda _: None, max_retries=1).healthcheck() is False


def test_factory_falls_back_to_local_without_key():
    cfg = EmbeddingConfig(provider="cohere", cohere_api_key=None, allow_local_fallback=True)
    assert isinstance(select_embedder(cfg), LocalEmbedder)


def test_factory_raises_when_fallback_disabled():
    cfg = EmbeddingConfig(provider="cohere", cohere_api_key=None, allow_local_fallback=False)
    with pytest.raises(EmbeddingUnavailable):
        select_embedder(cfg)


def test_factory_uses_hosted_when_preflight_healthy():
    cfg = EmbeddingConfig(provider="cohere", cohere_api_key="key")
    emb = select_embedder(cfg, client=_client(lambda r: httpx.Response(200, json=_v2(1))))
    assert isinstance(emb, CohereEmbedder)


def test_factory_falls_back_when_preflight_fails():
    cfg = EmbeddingConfig(provider="cohere", cohere_api_key="key", allow_local_fallback=True, max_retries=0)
    emb = select_embedder(cfg, client=_client(lambda r: httpx.Response(503, text="down")))
    assert isinstance(emb, LocalEmbedder)
