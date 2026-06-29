"""Retrieval-quality evaluation, recorded as a tracked metric over time.

recall@k and MRR are computed at the *document* level (a query is satisfied if the
gold document appears among the retrieved docs), so multiple chunks of the same
doc collapse to one. Every run is written to the control plane's eval_runs table
so quality is observable across changes, not a one-off print.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Callable

from .control_plane import ControlPlane
from .retrieval import Retriever


@dataclass(frozen=True)
class EvalQuery:
    query: str
    gold_doc_id: str


@dataclass(frozen=True)
class EvalResult:
    recall_at_k: float
    mrr: float
    k: int
    n_queries: int


def dedupe_doc_ids(doc_ids: list[str]) -> list[str]:
    """Collapse repeated docs (multiple chunks of one doc) to first occurrence."""
    seen: list[str] = []
    for d in doc_ids:
        if d not in seen:
            seen.append(d)
    return seen


def evaluate(queries: list[EvalQuery], k: int, retrieve_doc_ids: Callable[[str, int], list[str]]) -> EvalResult:
    if not queries:
        return EvalResult(0.0, 0.0, k, 0)
    hits = 0
    rr_sum = 0.0
    for q in queries:
        ranked = dedupe_doc_ids(retrieve_doc_ids(q.query, k))
        if q.gold_doc_id in ranked:
            hits += 1
            rr_sum += 1.0 / (ranked.index(q.gold_doc_id) + 1)
    n = len(queries)
    return EvalResult(recall_at_k=hits / n, mrr=rr_sum / n, k=k, n_queries=n)


def run_eval(
    queries: list[EvalQuery],
    k: int,
    retriever: Retriever,
    cp: ControlPlane,
    *,
    notes: str | None = None,
) -> EvalResult:
    result = evaluate(queries, k, lambda q, kk: [h.doc_id for h in retriever.retrieve(q, kk)])
    cp.record_eval_run(
        run_id=uuid.uuid4().hex,
        provider=retriever.embedder.name,
        model=retriever.embedder.model,
        k=k,
        n_queries=result.n_queries,
        recall_at_k=result.recall_at_k,
        mrr=result.mrr,
        params={"k": k},
        notes=notes,
    )
    return result
