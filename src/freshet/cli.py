"""Command-line entry point: ingest / query / eval / status.

State persists in the configured data dir (DuckDB control plane + LanceDB index),
so `ingest` in one invocation and `query`/`eval`/`status` in later ones share the
same index. Query/eval must use the same embedding provider the index was built
with — a model change requires a re-ingest (the pipeline enforces this).
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from .config import Config
from .control_plane import ControlPlane
from .corpus import load_squad
from .embedding import select_embedder
from .embedding.base import EmbeddingUnavailable
from .embedding.local import LocalEmbedder
from .eval import run_eval
from .generation import GenerationUnavailable, make_generator, run_faithfulness
from .index import VectorIndex
from .ingest import SourceDoc
from .pipeline import IngestPipeline
from .retrieval import Retriever
from .sweep import SweepPoint, run_sweep


def _stack(cfg: Config):
    return ControlPlane(cfg.duckdb_path), VectorIndex(cfg.lancedb_path), select_embedder(cfg.embedding)


def cmd_ingest(args, cfg: Config) -> None:
    cp, index, embedder = _stack(cfg)
    docs, _ = load_squad(cfg.data_dir, args.limit_docs, args.limit_queries)
    print(f"loaded {len(docs)} docs from SQuAD; embedding with {embedder.name}/{embedder.model} ...")
    r = IngestPipeline(cfg, cp, index, embedder).run(docs)
    print(f"  new={r.new} changed={r.changed} unchanged={r.unchanged} deleted={r.deleted}")
    print(f"  docs_embedded={r.docs_embedded} vectors_added={r.vectors_added} vectors_deleted={r.vectors_deleted}")
    print(f"  index now holds {index.count()} vectors")
    cp.set_meta("limit_docs", args.limit_docs)
    cp.set_meta("limit_queries", args.limit_queries)
    cp.close()


def cmd_query(args, cfg: Config) -> None:
    cp, index, embedder = _stack(cfg)
    hits = Retriever(cp, index, embedder).retrieve(args.text, k=args.k)
    if not hits:
        print("no results — is the index built? run `freshet ingest` first.")
    for h in hits:
        print(f"  {h.doc_id}  dist={h.distance:.3f}  {h.text[:90]}")
    cp.close()


def cmd_eval(args, cfg: Config) -> None:
    cp, index, embedder = _stack(cfg)
    _, queries = load_squad(cfg.data_dir, args.limit_docs, args.limit_queries)
    res = run_eval(queries, k=args.k, retriever=Retriever(cp, index, embedder), cp=cp, notes=args.notes)
    print(f"recall@{res.k}={res.recall_at_k:.3f}  mrr={res.mrr:.3f}  over {res.n_queries} queries")
    cp.close()


def cmd_status(args, cfg: Config) -> None:
    cp, index, _ = _stack(cfg)
    c = cp.counts()
    print(f"docs: active={c['active_docs']} deleted={c['deleted_docs']} | chunks={c['chunks']} "
          f"| vectors(cp)={c['vectors']} vectors(index)={index.count()}")
    print(f"stale docs (> {cfg.freshness_sla_seconds}s SLA): {len(cp.stale_documents(cfg.freshness_sla_seconds))}")
    row = cp.con.execute(
        "SELECT k, recall_at_k, mrr, n_queries FROM eval_runs ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    print("last eval:", f"recall@{row[0]}={row[1]:.3f} mrr={row[2]:.3f} n={row[3]}" if row else "none yet")
    m = cp.con.execute(
        "SELECT provider, count(*), round(avg(latency_ms)) FROM embed_metrics GROUP BY provider"
    ).fetchall()
    print("embed metrics (provider, calls, avg_ms):", m or "none yet")
    cp.close()


def cmd_sweep(args, cfg: Config) -> None:
    cp = ControlPlane(cfg.duckdb_path)
    docs, queries = load_squad(cfg.data_dir, args.limit_docs, args.limit_queries)
    points = [
        SweepPoint(m, cs, ov)
        for m in args.models for cs in args.chunk_sizes for ov in args.overlaps
        if ov < cs
    ]
    cache: dict[str, LocalEmbedder] = {}

    def embedder_for(model: str) -> LocalEmbedder:
        return cache.setdefault(model, LocalEmbedder(model))

    work = Path(tempfile.mkdtemp(prefix="freshet-sweep-"))
    print(f"sweeping {len(points)} configs x k={args.k} on {len(docs)} docs / {len(queries)} queries "
          f"(local embeddings, free) ...")
    results = run_sweep(points, args.k, docs, queries, embedder_for=embedder_for, work_dir=work, record_to=cp)

    print("\n  recall   mrr    model                              chunk  ov    k  vecs  build_ms")
    for r in results[: args.top]:
        print(f"  {r.recall_at_k:.3f}   {r.mrr:.3f}  {r.model:<32} {r.chunk_size:>5} {r.overlap:>3} {r.k:>4} "
              f"{r.n_vectors:>5} {r.build_ms:>8.0f}")
    best = results[0]
    print(f"\nbest: model={best.model} chunk_size={best.chunk_size} overlap={best.overlap} k={best.k} "
          f"-> recall@{best.k}={best.recall_at_k:.3f} mrr={best.mrr:.3f}")
    cp.close()


def cmd_ask(args, cfg: Config) -> None:
    cp, index, embedder = _stack(cfg)
    hits = Retriever(cp, index, embedder).retrieve(args.text, k=args.k)
    if not hits:
        print("no results — is the index built? run `freshet ingest` first.")
        cp.close()
        return
    contexts = [h.text for h in hits]
    gen = make_generator(cfg.generation)
    result = gen.generate(args.text, contexts)
    grounded = gen.judge_groundedness(result.answer, contexts)
    print(f"\nA: {result.answer}\n")
    cited = []
    for h in hits:
        if h.doc_id not in cited:
            cited.append(h.doc_id)
    print(f"citations (docs): {', '.join(cited)}")
    print(f"groundedness: score={grounded.score:.2f} grounded={grounded.grounded} "
          f"| model={result.model} latency_ms={result.latency_ms:.0f}")
    cp.close()


def cmd_faithfulness(args, cfg: Config) -> None:
    cp, index, embedder = _stack(cfg)
    _, queries = load_squad(cfg.data_dir, args.limit_docs, args.limit_queries)
    queries = queries[: args.limit]
    gen = make_generator(cfg.generation)
    print(f"scoring groundedness over {len(queries)} answers with {gen.model} "
          f"(2 chat calls each) ...")
    res = run_faithfulness(queries, k=args.k, retriever=Retriever(cp, index, embedder),
                           generator=gen, cp=cp, notes=args.notes)
    print(f"mean_groundedness={res.mean_score:.3f}  grounded_rate={res.grounded_rate:.3f}  "
          f"answer_rate={res.answer_rate:.3f}  over {res.n_queries} queries")
    cp.close()


def cmd_simulate_change(args, cfg: Config) -> None:
    """Demo incremental behavior: edit/add/delete one doc and re-ingest the live index."""
    cp, index, embedder = _stack(cfg)
    limit_docs = int(cp.get_meta("limit_docs", "150"))
    limit_queries = int(cp.get_meta("limit_queries", "60"))
    docs, _ = load_squad(cfg.data_dir, limit_docs, limit_queries)
    by_id = {d.doc_id: d for d in docs}

    target = args.doc_id or next(iter(cp.active_hashes()), None)
    if args.op in ("edit", "delete") and (target is None or target not in by_id):
        print(f"no active doc to {args.op} (target={target}); run `freshet ingest` first.")
        cp.close()
        return

    if args.op != "add":
        b = cp.get_document(target)
        print(f"before: doc {target} revision={b['revision']} vectors={len(cp.vector_ids_for_doc(target))}")

    if args.op == "edit":
        d = by_id[target]
        by_id[target] = SourceDoc(d.doc_id, d.text + "\n\n[SIMULATED EDIT]", d.source_uri)
        corpus = list(by_id.values())
    elif args.op == "delete":
        del by_id[target]
        corpus = list(by_id.values())
    else:  # add
        target = "simulated-doc"
        corpus = docs + [SourceDoc(target, "A freshly added document about incremental indexing and freshness.", "sim")]

    r = IngestPipeline(cfg, cp, index, embedder).run(corpus)
    print(f"run: new={r.new} changed={r.changed} unchanged={r.unchanged} deleted={r.deleted} "
          f"| docs_embedded={r.docs_embedded} vectors_added={r.vectors_added} vectors_deleted={r.vectors_deleted}")
    after = cp.get_document(target)
    print(f"after:  doc {target} revision={after['revision']} status={after['status']} "
          f"vectors={len(cp.vector_ids_for_doc(target))}")
    print("note: an --edit/--delete leaves the index drifted from source; re-run `freshet ingest` to reset.")
    cp.close()


def cmd_dashboard(args, cfg: Config) -> None:
    import subprocess
    import sys

    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("streamlit is not installed. Install the dashboard extra:\n  uv sync --extra dashboard")
        return
    app = Path(__file__).resolve().parent / "dashboard" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], check=False)


def main() -> None:
    p = argparse.ArgumentParser(prog="freshet", description="RAG data infrastructure CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="load SQuAD and (re)build the index incrementally")
    pi.add_argument("--limit-docs", type=int, default=150)
    pi.add_argument("--limit-queries", type=int, default=60)
    pi.set_defaults(func=cmd_ingest)

    pq = sub.add_parser("query", help="retrieve chunks for a query string")
    pq.add_argument("text")
    pq.add_argument("-k", type=int, default=5)
    pq.set_defaults(func=cmd_query)

    pe = sub.add_parser("eval", help="recall@k / MRR over SQuAD questions")
    pe.add_argument("-k", type=int, default=5)
    pe.add_argument("--limit-docs", type=int, default=150)
    pe.add_argument("--limit-queries", type=int, default=60)
    pe.add_argument("--notes", default=None)
    pe.set_defaults(func=cmd_eval)

    ps = sub.add_parser("status", help="counts, freshness, last eval, embed metrics")
    ps.set_defaults(func=cmd_status)

    pw = sub.add_parser("sweep", help="grid-search chunk/model/k on local embeddings; rank by recall@k")
    pw.add_argument("--models", nargs="+", default=["BAAI/bge-small-en-v1.5"])
    pw.add_argument("--chunk-sizes", nargs="+", type=int, default=[256, 512, 1024])
    pw.add_argument("--overlaps", nargs="+", type=int, default=[64])
    pw.add_argument("--k", nargs="+", type=int, default=[1, 3, 5])
    pw.add_argument("--top", type=int, default=10)
    pw.add_argument("--limit-docs", type=int, default=150)
    pw.add_argument("--limit-queries", type=int, default=60)
    pw.set_defaults(func=cmd_sweep)

    pa = sub.add_parser("ask", help="retrieve context and generate a grounded answer (+ groundedness)")
    pa.add_argument("text")
    pa.add_argument("-k", type=int, default=5)
    pa.set_defaults(func=cmd_ask)

    pf = sub.add_parser("faithfulness", help="LLM-judge groundedness of generated answers over the dataset")
    pf.add_argument("-k", type=int, default=5)
    pf.add_argument("--limit", type=int, default=8, help="number of queries to score (2 chat calls each)")
    pf.add_argument("--limit-docs", type=int, default=150)
    pf.add_argument("--limit-queries", type=int, default=60)
    pf.add_argument("--notes", default=None)
    pf.set_defaults(func=cmd_faithfulness)

    psc = sub.add_parser("simulate-change", help="demo incremental re-embed/purge on the live index")
    psc.add_argument("--op", choices=["edit", "delete", "add"], default="edit")
    psc.add_argument("--doc-id", default=None, help="target doc id (default: first active doc)")
    psc.set_defaults(func=cmd_simulate_change)

    pd_ = sub.add_parser("dashboard", help="launch the Streamlit dashboard (needs the dashboard extra)")
    pd_.set_defaults(func=cmd_dashboard)

    args = p.parse_args()
    try:
        args.func(args, Config.from_env())
    except EmbeddingUnavailable as e:
        print(f"\nembedding provider unavailable: {e}")
        print("the hosted provider is likely rate-limited. Options: retry shortly (already-embedded "
              "docs are skipped on re-run), set FRESHET_EMBED_PROVIDER=local, or lower --limit-docs / "
              "FRESHET_EMBED_BATCH_SIZE.")
        raise SystemExit(1) from None
    except GenerationUnavailable as e:
        print(f"\ngeneration unavailable: {e}")
        print("generation needs a COHERE_API_KEY (no local LLM fallback). If rate-limited, retry shortly "
              "or lower --limit.")
        raise SystemExit(1) from None
