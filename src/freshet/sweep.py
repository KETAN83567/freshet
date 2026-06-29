"""Config sweep: grid-search chunking / embedding-model / k against the eval set.

This is deterministic compute, not agent work — for each (model, chunk_size,
overlap) it builds an isolated index and embeds the corpus once, then scores every
requested k off a single retrieval pass (retrieve at max-k, slice per k). Runs on
local embeddings by default so a sweep costs nothing; the winning config can then
be applied with the hosted provider.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .config import ChunkConfig, Config
from .control_plane import ControlPlane
from .embedding.base import EmbeddingProvider
from .eval import EvalQuery, dedupe_doc_ids
from .index import VectorIndex
from .ingest import SourceDoc
from .pipeline import IngestPipeline
from .retrieval import Retriever


@dataclass(frozen=True)
class SweepPoint:
    model: str
    chunk_size: int
    overlap: int


@dataclass(frozen=True)
class SweepResult:
    model: str
    chunk_size: int
    overlap: int
    k: int
    recall_at_k: float
    mrr: float
    n_queries: int
    n_vectors: int
    build_ms: float


def _metrics(ranked: list[str], gold: str, k: int) -> tuple[int, float]:
    top = ranked[:k]
    if gold in top:
        return 1, 1.0 / (top.index(gold) + 1)
    return 0, 0.0


def run_sweep(
    points: Iterable[SweepPoint],
    k_values: list[int],
    corpus: list[SourceDoc],
    queries: list[EvalQuery],
    *,
    embedder_for: Callable[[str], EmbeddingProvider],
    work_dir: Path,
    record_to: ControlPlane | None = None,
) -> list[SweepResult]:
    max_k = max(k_values)
    results: list[SweepResult] = []

    for i, pt in enumerate(points):
        point_dir = work_dir / f"point_{i}"
        point_dir.mkdir(parents=True, exist_ok=True)
        cp = ControlPlane(point_dir / "cp.duckdb")
        index = VectorIndex(point_dir / "lancedb")
        embedder = embedder_for(pt.model)
        cfg = Config(data_dir=point_dir, chunk=ChunkConfig(size=pt.chunk_size, overlap=pt.overlap))

        t0 = time.perf_counter()
        IngestPipeline(cfg, cp, index, embedder).run(corpus)
        build_ms = (time.perf_counter() - t0) * 1000
        n_vectors = index.count()

        retriever = Retriever(cp, index, embedder)
        ranked = [(dedupe_doc_ids([h.doc_id for h in retriever.retrieve(q.query, max_k)]), q.gold_doc_id) for q in queries]
        n = len(queries) or 1

        for k in k_values:
            hits = 0
            rr = 0.0
            for docs, gold in ranked:
                h, r = _metrics(docs, gold, k)
                hits += h
                rr += r
            res = SweepResult(pt.model, pt.chunk_size, pt.overlap, k, hits / n, rr / n, len(queries), n_vectors, build_ms)
            results.append(res)
            if record_to is not None:
                record_to.record_sweep_run(
                    model=pt.model, chunk_size=pt.chunk_size, overlap=pt.overlap, k=k,
                    recall_at_k=res.recall_at_k, mrr=res.mrr, n_queries=res.n_queries,
                    n_vectors=n_vectors, build_ms=build_ms,
                )
        cp.close()

    results.sort(key=lambda r: (r.recall_at_k, r.mrr), reverse=True)
    return results
