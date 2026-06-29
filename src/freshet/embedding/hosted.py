"""Hosted embedding provider (Cohere v2 /embed) — the real network boundary.

API-key auth, batching under rate limits, and exponential-backoff-with-jitter
retries on 429/5xx (the shared retry loop lives in `freshet._http`). The number of
retries a call cost and its final HTTP status are recorded to the control plane's
embed_metrics table.

Failure policy (in `_http.post_json_with_retries`):
  - 429 / 5xx / timeout / transport error -> retryable, backoff and retry
  - other 4xx (401 bad key, 400 bad request) -> non-retryable, raise immediately
  - retries exhausted -> EmbeddingUnavailable (caller decides: fall back, or fail)
"""

from __future__ import annotations

import time
from typing import Callable, Sequence

import httpx

from .._http import HostedHTTPError, post_json_with_retries
from .base import EmbedResult, EmbeddingUnavailable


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

    def _embed_batch(self, texts: list[str], input_type: str) -> tuple[list[list[float]], int, int]:
        """Returns (vectors, retries, final_http_status)."""
        body = {"model": self.model, "texts": texts, "input_type": input_type, "embedding_types": ["float"]}
        try:
            resp, retries = post_json_with_retries(
                self._client, self.base_url, headers=self._headers(), json=body,
                max_retries=self.max_retries, base_backoff=self.base_backoff_s,
                max_backoff=self.max_backoff_s, sleep=self._sleep,
            )
        except HostedHTTPError as e:
            raise EmbeddingUnavailable(str(e)) from e
        return self._parse(resp.json()), retries, resp.status_code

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
