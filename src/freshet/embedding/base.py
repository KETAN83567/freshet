"""Embedding provider contract.

The rest of the pipeline depends only on `EmbeddingProvider` and `EmbedResult` —
never on whether a vector came from a local model or a hosted API. That
indifference is the point: the provider is a swappable, observable boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable


@dataclass
class EmbedResult:
    vectors: list[list[float]]
    provider: str
    model: str
    dim: int
    latency_ms: float
    retries: int = 0
    http_status: int | None = None
    status: str = "ok"  # 'ok' | 'fallback'


class EmbeddingError(RuntimeError):
    """Base class for embedding failures."""


class EmbeddingUnavailable(EmbeddingError):
    """A provider cannot serve: missing/invalid key, or down after exhausting retries.

    Caught at run selection time to trigger a fallback; raised mid-run to fail the
    run rather than silently mixing embedding spaces.
    """


@runtime_checkable
class EmbeddingProvider(Protocol):
    name: str
    model: str

    def embed_documents(self, texts: Sequence[str]) -> EmbedResult:
        """Embed passages for indexing (asymmetric: 'document' role)."""
        ...

    def embed_query(self, text: str) -> EmbedResult:
        """Embed a query for retrieval (asymmetric: 'query' role)."""
        ...

    def healthcheck(self) -> bool:
        """Cheap preflight: can this provider serve right now?"""
        ...
