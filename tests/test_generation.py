"""Generation + faithfulness judge, driven by mocked Cohere v2 chat responses."""

import json

import httpx
import pytest

from freshet.config import GenerationConfig
from freshet.generation import (
    CohereGenerator,
    GenerationUnavailable,
    Groundedness,
    _parse_groundedness,
    make_generator,
)


def _chat_response(text: str) -> dict:
    return {"message": {"content": [{"type": "text", "text": text}]}}


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _gen(handler, **kw) -> CohereGenerator:
    return CohereGenerator("key", client=_client(handler), sleep=lambda _: None, **kw)


def test_parse_groundedness_json():
    g = _parse_groundedness('{"grounded": true, "score": 0.8}')
    assert g == Groundedness(True, 0.8)


def test_parse_groundedness_markdown_wrapped():
    g = _parse_groundedness('Sure!\n```json\n{"grounded": false, "score": 0.2}\n```')
    assert g.grounded is False and g.score == 0.2


def test_parse_groundedness_fallback_on_non_json():
    assert _parse_groundedness("yes this is grounded (true)").grounded is True
    assert _parse_groundedness("no, not supported").grounded is False


def test_generate_builds_context_and_returns_answer():
    seen = {}

    def handler(request):
        body = json.loads(request.content)
        seen["content"] = body["messages"][-1]["content"]
        return httpx.Response(200, json=_chat_response("Denver won."))

    res = _gen(handler).generate("Who won?", ["The Broncos won the game."])
    assert res.answer == "Denver won."
    assert "Context:" in seen["content"] and "Broncos" in seen["content"]


def test_judge_groundedness_parses_score():
    g = _gen(lambda r: httpx.Response(200, json=_chat_response('{"grounded": true, "score": 1.0}'))).judge_groundedness(
        "Denver won.", ["The Broncos (Denver) won."]
    )
    assert g.grounded is True and g.score == 1.0


def test_generate_retries_then_succeeds_on_429():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429, json={"m": "slow"}) if calls["n"] == 1 else httpx.Response(200, json=_chat_response("ok"))

    res = _gen(handler, max_retries=3).generate("q", ["ctx"])
    assert res.answer == "ok" and res.retries == 1 and calls["n"] == 2


def test_make_generator_requires_key():
    with pytest.raises(GenerationUnavailable):
        make_generator(GenerationConfig(cohere_api_key=None))


def test_make_generator_builds_when_key_present():
    gen = make_generator(GenerationConfig(cohere_api_key="key", chat_model="command-a-03-2025"))
    assert isinstance(gen, CohereGenerator) and gen.model == "command-a-03-2025"
