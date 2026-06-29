"""Dagster orchestration (optional `orchestration` extra).

Models the refresh as an asset graph — corpus -> retrieval_index -> eval_metrics
— so the incremental ingest + eval run on a schedule with materialization
lineage and metadata visible in the Dagster UI (`dagster dev`). Each asset reuses
the same tested pipeline code the CLI does; Dagster only adds scheduling,
lineage, and observability on top.

Run:  uv run --extra orchestration dagster dev   (reads [tool.dagster] in pyproject)
"""

from __future__ import annotations

from dagster import (
    Definitions,
    ScheduleDefinition,
    asset,
    define_asset_job,
)

from .config import Config
from .control_plane import ControlPlane
from .corpus import load_squad
from .embedding import select_embedder
from .eval import run_eval
from .index import VectorIndex
from .pipeline import IngestPipeline
from .retrieval import Retriever

LIMIT_DOCS = 150
LIMIT_QUERIES = 60
EVAL_K = 5


@asset
def corpus(context) -> None:
    """Materialize the source corpus (cached SQuAD snapshot)."""
    cfg = Config.from_env()
    docs, queries = load_squad(cfg.data_dir, LIMIT_DOCS, LIMIT_QUERIES)
    context.add_output_metadata({"docs": len(docs), "queries": len(queries)})


@asset(deps=[corpus])
def retrieval_index(context) -> None:
    """Incrementally (re)build the index: embed only changed docs, purge deleted."""
    cfg = Config.from_env()
    cp = ControlPlane(cfg.duckdb_path)
    index = VectorIndex(cfg.lancedb_path)
    embedder = select_embedder(cfg.embedding)
    docs, _ = load_squad(cfg.data_dir, LIMIT_DOCS, LIMIT_QUERIES)
    r = IngestPipeline(cfg, cp, index, embedder).run(docs)
    cp.close()
    context.add_output_metadata({
        "provider": embedder.name,
        "model": embedder.model,
        "docs_embedded": r.docs_embedded,
        "unchanged": r.unchanged,
        "vectors_added": r.vectors_added,
        "vectors_deleted": r.vectors_deleted,
        "index_vectors": index.count(),
    })


@asset(deps=[retrieval_index])
def eval_metrics(context) -> None:
    """Score retrieval quality against the gold labels and record the run."""
    cfg = Config.from_env()
    cp = ControlPlane(cfg.duckdb_path)
    index = VectorIndex(cfg.lancedb_path)
    embedder = select_embedder(cfg.embedding)
    _, queries = load_squad(cfg.data_dir, LIMIT_DOCS, LIMIT_QUERIES)
    res = run_eval(queries, k=EVAL_K, retriever=Retriever(cp, index, embedder), cp=cp, notes="dagster")
    cp.close()
    context.add_output_metadata({"recall_at_k": res.recall_at_k, "mrr": res.mrr, "k": res.k, "n_queries": res.n_queries})


freshet_refresh = define_asset_job("freshet_refresh", selection=[corpus, retrieval_index, eval_metrics])
daily_refresh = ScheduleDefinition(name="daily_refresh", job=freshet_refresh, cron_schedule="0 6 * * *")

defs = Definitions(
    assets=[corpus, retrieval_index, eval_metrics],
    jobs=[freshet_refresh],
    schedules=[daily_refresh],
)
