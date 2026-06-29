"""Hosted embedding provider (Cohere v2 /embed) — the real network boundary.

This is where the engineering lives: API-key auth, request timeouts, batching
under rate limits, and an explicit exponential-backoff-with-jitter retry loop for
429s and 5xx. The retry loop is hand-written (not hidden behind a decorator) so we
can record exactly how many retries a call cost and the final HTTP status — that
data lands in the control plane's embed_metrics table.

Failure policy:
  - 429 / 5xx / timeout / transport error -> retryable, backoff and retry
  - other 4xx (401 bad key, 400 bad request) -> non-retryable, raise immediately
  - retries exhausted -> EmbeddingUnavailable (caller decides: fall back, or fail)
"""

from __future__ import annotations

import random
import time
from typing import Callable, Sequence

import httpx

from .base import EmbedResult, EmbeddingUnavailable

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class _Retryable(Exception):
    def __init__(self, http_status: int | None, detail: str):
        self.http_status = http_status
        self.detail = detail
        super().__init__(detail)


class CohereEmbedder:
    name = "cohere"

    def __init__(
        self,
        api_key: str,
        model: str = "embed-english-v3.0",
        base_url: str = "https://api.cohere.com/v2/embed",
        *,
        timeout_s: float = 30.0,
        max_retries: int = 4,
        batch_size: int = 64,
        base_backoff_s: float = 0.5,
        max_backoff_s: float = 10.0,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.batch_size = batch_size
        self.base_backoff_s = base_backoff_s
        self.max_backoff_s = max_backoff_s
        self._sleep = sleep
        self._client = client or httpx.Client(timeout=timeout_s)

    # --- HTTP -------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _parse(self, payload: dict) -> list[list[float]]:
        # v2 nests under embeddings.float; tolerate a v1-style flat list too.
        emb = payload.get("embeddings")
        if isinstance(emb, dict):
            return emb.get("float") or emb.get("float_")  # type: ignore[return-value]
        if isinstance(emb, list):
            return emb
        raise EmbeddingUnavailable(f"unexpected response shape: keys={list(payload)}")

    def _post_once(self, texts: list[str], input_type: str) -> tuple[list[list[float]], int]:
        body = {
            "model": self.model,
            "texts": texts,
            "input_type": input_type,
            "embedding_types": ["float"],
        }
        try:
            resp = self._client.post(self.base_url, json=body, headers=self._headers())
        except (httpx.TimeoutException, httpx.TransportError) as e:
            raise _Retryable(None, f"transport: {type(e).__name__}") from e

        if resp.status_code == 200:
            return self._parse(resp.json()), 200
        if resp.status_code in _RETRYABLE_STATUS:
            raise _Retryable(resp.status_code, f"http {resp.status_code}")
        # Non-retryable client error (e.g. 401 invalid key, 400 bad request).
        raise EmbeddingUnavailable(f"non-retryable http {resp.status_code}: {resp.text[:200]}")

    def _backoff(self, attempt: int) -> float:
        delay = min(self.base_backoff_s * (2 ** attempt), self.max_backoff_s)
        return delay + random.uniform(0, delay * 0.5)  # full-ish jitter

    def _embed_batch(self, texts: list[str], input_type: str) -> tuple[list[list[float]], int, int]:
        """Returns (vectors, retries, final_http_status)."""
        last_status: int | None = None
        for attempt in range(self.max_retries + 1):
            try:
                vectors, status = self._post_once(texts, input_type)
                return vectors, attempt, status
            except _Retryable as r:
                last_status = r.http_status
                if attempt >= self.max_retries:
                    raise EmbeddingUnavailable(
                        f"exhausted {self.max_retries} retries (last: {r.detail})"
                    ) from r
                self._sleep(self._backoff(attempt))
        raise EmbeddingUnavailable(f"exhausted retries (last status {last_status})")  # pragma: no cover

    def _embed(self, texts: Sequence[str], input_type: str) -> EmbedResult:
        texts = list(texts)
        all_vecs: list[list[float]] = []
        total_retries = 0
        last_status: int | None = None
        t0 = time.perf_counter()
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            vecs, retries, status = self._embed_batch(batch, input_type)
            all_vecs.extend(vecs)
            total_retries += retries
            last_status = status
        latency_ms = (time.perf_counter() - t0) * 1000
        dim = len(all_vecs[0]) if all_vecs else 0
        return EmbedResult(
            vectors=all_vecs, provider=self.name, model=self.model, dim=dim,
            latency_ms=latency_ms, retries=total_retries, http_status=last_status,
        )

    # --- protocol ---------------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> EmbedResult:
        return self._embed(texts, "search_document")

    def embed_query(self, text: str) -> EmbedResult:
        return self._embed([text], "search_query")

    def healthcheck(self) -> bool:
        if not self.api_key:
            return False
        try:
            self._embed_batch(["ping"], "search_query")
            return True
        except EmbeddingUnavailable:
            return False
