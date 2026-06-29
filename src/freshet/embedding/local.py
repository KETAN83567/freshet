"""Local embedding provider (fastembed / ONNX, CPU).

The default fallback: no network, no key, no cost. The model is loaded lazily so
that simply *constructing* a LocalEmbedder (e.g. as a standby during hosted
selection) doesn't trigger a model download.
"""

from __future__ import annotations

import time
from typing import Sequence

from .base import EmbedResult


class LocalEmbedder:
    name = "local"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        self.model = model
        self._model = None  # lazy

    def _ensure(self):
        if self._model is None:
            from fastembed import TextEmbedding  # imported lazily; heavy import

            self._model = TextEmbedding(model_name=self.model)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> EmbedResult:
        model = self._ensure()
        t0 = time.perf_counter()
        vectors = [v.tolist() for v in model.embed(list(texts))]
        latency_ms = (time.perf_counter() - t0) * 1000
        dim = len(vectors[0]) if vectors else 0
        return EmbedResult(vectors=vectors, provider=self.name, model=self.model, dim=dim, latency_ms=latency_ms)

    def embed_query(self, text: str) -> EmbedResult:
        model = self._ensure()
        t0 = time.perf_counter()
        vectors = [v.tolist() for v in model.query_embed(text)]  # asymmetric query encoding
        latency_ms = (time.perf_counter() - t0) * 1000
        dim = len(vectors[0]) if vectors else 0
        return EmbedResult(vectors=vectors, provider=self.name, model=self.model, dim=dim, latency_ms=latency_ms)

    def healthcheck(self) -> bool:
        # Local is always selectable; the model downloads on first real use.
        return True
