"""Grounded answer generation + faithfulness (groundedness) evaluation.

`CohereGenerator` answers a question strictly from retrieved context (Cohere v2
chat, shared retry helper). `FaithfulnessJudge` is an LLM-as-judge that scores how
much of an answer is supported by that context — the standard way to catch
hallucination. Generation reuses the embedding Cohere key; there is no local
fallback (no local LLM), so it requires a key.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass

import httpx

from ._http import HostedHTTPError, post_json_with_retries
from .config import GenerationConfig
from .control_plane import ControlPlane
from .eval import EvalQuery
from .retrieval import Retriever

_GROUNDED_SYSTEM = (
    "Answer the question using ONLY the provided context. If the answer is not in the "
    "context, reply exactly: I don't know. Keep the answer to one or two sentences."
)
_JUDGE_SYSTEM = (
    "You are a strict grader. Given CONTEXT and an ANSWER, decide whether every claim in "
    "the ANSWER is supported by the CONTEXT. Reply with ONLY a JSON object: "
    '{"grounded": true|false, "score": <number 0..1>} where score is the fraction of the '
    "answer supported by the context. An 'I don't know' answer is grounded with score 1."
)


class GenerationUnavailable(RuntimeError):
    """The chat provider can't serve (missing key, or down after retries)."""


@dataclass
class GenResult:
    answer: str
    model: str
    latency_ms: float
    retries: int = 0


@dataclass(frozen=True)
class Groundedness:
    grounded: bool
    score: float


def _parse_groundedness(text: str) -> Groundedness:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0))
            return Groundedness(bool(d.get("grounded", False)), float(d.get("score", 0.0)))
        except (ValueError, TypeError):
            pass
    grounded = "true" in text.lower()  # defensive fallback if the judge didn't emit JSON
    return Groundedness(grounded, 1.0 if grounded else 0.0)


class CohereGenerator:
    name = "cohere"

    def __init__(
        self,
        api_key: str,
        model: str = "command-a-03-2025",
        base_url: str = "https://api.cohere.com/v2/chat",
        *,
        timeout_s: float = 60.0,
        max_retries: int = 4,
        client: httpx.Client | None = None,
        sleep=time.sleep,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.max_retries = max_retries
        self._sleep = sleep
        self._client = client or httpx.Client(timeout=timeout_s)

    def _chat(self, messages: list[dict]) -> tuple[str, int]:
        body = {"model": self.model, "messages": messages}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        try:
            resp, retries = post_json_with_retries(
                self._client, self.base_url, headers=headers, json=body,
                max_retries=self.max_retries, sleep=self._sleep,
            )
        except HostedHTTPError as e:
            raise GenerationUnavailable(str(e)) from e
        return resp.json()["message"]["content"][0]["text"], retries

    def generate(self, query: str, contexts: list[str]) -> GenResult:
        block = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        messages = [
            {"role": "system", "content": _GROUNDED_SYSTEM},
            {"role": "user", "content": f"Context:\n{block}\n\nQuestion: {query}"},
        ]
        t0 = time.perf_counter()
        text, retries = self._chat(messages)
        return GenResult(answer=text.strip(), model=self.model, latency_ms=(time.perf_counter() - t0) * 1000, retries=retries)

    def judge_groundedness(self, answer: str, contexts: list[str]) -> Groundedness:
        block = "\n\n".join(contexts)
        messages = [
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": f"CONTEXT:\n{block}\n\nANSWER:\n{answer}"},
        ]
        text, _ = self._chat(messages)
        return _parse_groundedness(text)

    def healthcheck(self) -> bool:
        try:
            self._chat([{"role": "user", "content": "Reply with: OK"}])
            return True
        except GenerationUnavailable:
            return False


def make_generator(cfg: GenerationConfig, *, client: httpx.Client | None = None) -> CohereGenerator:
    if not cfg.cohere_api_key:
        raise GenerationUnavailable("COHERE_API_KEY not set (generation has no local fallback)")
    return CohereGenerator(
        api_key=cfg.cohere_api_key, model=cfg.chat_model, base_url=cfg.chat_base_url,
        timeout_s=cfg.timeout_s, max_retries=cfg.max_retries, client=client,
    )


@dataclass(frozen=True)
class FaithfulnessResult:
    mean_score: float
    grounded_rate: float
    answer_rate: float  # fraction not answered "I don't know"
    n_queries: int


def run_faithfulness(
    queries: list[EvalQuery],
    k: int,
    retriever: Retriever,
    generator: CohereGenerator,
    cp: ControlPlane,
    *,
    notes: str | None = None,
) -> FaithfulnessResult:
    """For each query: retrieve -> generate a grounded answer -> judge groundedness."""
    scores: list[float] = []
    grounded = 0
    answered = 0
    for q in queries:
        contexts = [h.text for h in retriever.retrieve(q.query, k)]
        answer = generator.generate(q.query, contexts).answer
        if "i don't know" not in answer.lower():
            answered += 1
        g = generator.judge_groundedness(answer, contexts)
        scores.append(g.score)
        grounded += int(g.grounded)

    n = len(queries) or 1
    res = FaithfulnessResult(sum(scores) / n, grounded / n, answered / n, len(queries))
    cp.record_faithfulness_run(
        run_id=uuid.uuid4().hex, model=generator.model, n_queries=res.n_queries,
        mean_score=res.mean_score, grounded_rate=res.grounded_rate, answer_rate=res.answer_rate, notes=notes,
    )
    return res
