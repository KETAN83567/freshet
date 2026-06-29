"""Run-level embedding provider selection.

select_embedder() runs ONCE at the start of an indexing run and returns a single
provider used for that whole run. This is deliberate: falling back per-call would
mix embedding spaces (e.g. Cohere 1024-dim with local 384-dim) inside one index.
Transient errors are handled by the retry loop inside the hosted provider; only a
failed *preflight* triggers a fallback to local.
"""

from __future__ import annotations

import httpx

from ..config import EmbeddingConfig
from .base import EmbeddingProvider, EmbeddingUnavailable
from .hosted import CohereEmbedder
from .local import LocalEmbedder


def select_embedder(cfg: EmbeddingConfig, *, client: httpx.Client | None = None) -> EmbeddingProvider:
    if cfg.provider == "local":
        return LocalEmbedder(cfg.local_model)

    if cfg.provider == "cohere":
        if not cfg.cohere_api_key:
            return _fallback_or_raise(cfg, reason="COHERE_API_KEY not set")
        hosted = CohereEmbedder(
            api_key=cfg.cohere_api_key,
            model=cfg.cohere_model,
            base_url=cfg.cohere_base_url,
            timeout_s=cfg.timeout_s,
            max_retries=cfg.max_retries,
            batch_size=cfg.batch_size,
            client=client,
        )
        if hosted.healthcheck():
            return hosted
        return _fallback_or_raise(cfg, reason="hosted preflight healthcheck failed")

    raise ValueError(f"unknown embedding provider: {cfg.provider!r}")


def _fallback_or_raise(cfg: EmbeddingConfig, *, reason: str) -> EmbeddingProvider:
    if cfg.allow_local_fallback:
        return LocalEmbedder(cfg.local_model)
    raise EmbeddingUnavailable(f"{reason} and local fallback is disabled")
