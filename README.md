# Freshet

**RAG data infrastructure that treats the retrieval index as engineered, observable data — not a one-shot embedding script.**

Most RAG demos embed a folder of documents once and call it done. Freshet is the
data-engineering counterpart: a corpus that *changes* is ingested **incrementally**,
re-embedded **only where it changed**, served from a vector index with a **freshness
SLA**, traced **source document → chunk → vector** with full **lineage**, governed for
**deletion/purge propagation**, and continuously **evaluated** so retrieval quality is
a monitored metric rather than a vibe.

Embeddings run against a **real hosted API** (Cohere) over a genuine network boundary —
API-key auth, rate limits, latency, and 429/5xx failures that are engineered around
(timeouts, exponential backoff, batch sizing, observability). A local CPU model
(`fastembed`) is the **fallback**, selected by a preflight health check, so the project
runs end-to-end with **zero accounts** while still demonstrating real managed-service
integration when a key is present.

> Sibling project: **[PulseDB](https://github.com/KETAN83567/pulsedb)** — a local-first
> batch analytics warehouse (dlt → DuckDB → dbt → Dagster). Freshet deliberately covers
> the ground PulseDB doesn't: real-time AI-serving data infrastructure.

## Architecture

```mermaid
flowchart LR
    SRC["Source corpus<br/>SQuAD / docs"] --> ING["Ingest<br/>content-hash change detection"]
    ING -->|"new / changed only"| EMB{"Embedding boundary"}
    EMB -->|"hosted (preferred)"| COH["Cohere API<br/>retry/backoff, 429 handling"]
    EMB -->|"preflight fallback"| LOC["Local fastembed<br/>CPU, free"]
    EMB --> IDX[("LanceDB<br/>vector index")]
    ING --> CP[("DuckDB control plane<br/>manifest, lineage, freshness<br/>eval, embed-metrics, sweeps")]
    EMB --> CP
    Q["Query"] --> RET["Retrieval"]
    RET --> IDX
    RET --> CP
    RET --> EVAL["Eval<br/>recall@k, MRR"]
    RET --> GEN["Generate answer<br/>Cohere chat"]
    GEN --> JUDGE["Faithfulness judge<br/>LLM-as-judge"]
    EVAL --> CP
    JUDGE --> CP
    SWEEP["Config sweep"] --> CP
    CP --> DASH["Streamlit dashboard"]
    CP --> DAG["Dagster schedule"]
```

- **DuckDB control plane** — the metadata source of truth: ingestion manifest, doc→chunk→vector lineage, freshness state, eval history, per-call embedding metrics, sweep results. (Reuses the engine behind PulseDB.)
- **LanceDB index** — the vectors themselves; embedded, file-based, no server.
- **Embedding boundary** — a provider protocol with a local impl and a hosted Cohere impl; the rest of the system never knows which served a vector.

## What it demonstrates

| Capability | How |
|---|---|
| Incremental processing | Content-hash change detection re-embeds only new/changed docs; unchanged docs are skipped. |
| Lineage / traceability | Every retrieved chunk maps back to its source document via the control plane. |
| Governance by design | Deleting a doc purges its vectors through lineage — no orphans (enforced by test). |
| Freshness SLA | Docs whose source moved but index hasn't caught up are flagged stale past a configurable lag. |
| Real managed-service boundary | Cohere over HTTP with key auth, exponential backoff + jitter on 429/5xx, batch sizing, and run-level fallback to local (never mid-run — that would mix embedding spaces). |
| Observability | Every embed call records provider, latency, retries, and fallback status to DuckDB. |
| Eval as monitoring | recall@k / MRR over gold labels, recorded per run so quality is tracked over time. |
| Grounded generation + faithfulness | Answers generated strictly from retrieved context (Cohere chat); an LLM-as-judge scores groundedness to catch hallucination. |
| Systematic tuning | A config sweep grid-searches chunk size / model / k and ranks by recall@k. |
| Orchestration | A Dagster asset graph (`corpus → retrieval_index → eval_metrics`) on a daily schedule. |

## Results

Demonstration scale (small SQuAD subsets), all reproducible via the CLI:

- **Live hosted retrieval** — recall@5 **1.000**, MRR **0.878** over 15 SQuAD questions (25-doc index, Cohere `embed-english-v3.0`, ~360 ms/call).
- **Config sweep** (local embeddings, 60 docs / 40 queries) — best config **chunk_size=256, overlap=32, k=5 → recall@5 0.975**. Finding: at k=5, chunk_size **256 > 512 > 128** — and 128-char chunks produce ~4× the vectors without improving recall.
- **Orchestrated run** (Dagster, local, 150 docs) — recall@5 **0.95**, MRR **0.72** over 60 queries.
- **Faithfulness** (Cohere `command-a-03-2025` as judge) — mean groundedness **1.00** over the sampled answers; generated answers are supported by retrieved context (e.g. *"Which team won Super Bowl 50?" → "The Denver Broncos won Super Bowl 50."*, groundedness 1.00).

## Quickstart

```bash
# 1. install (uv): core only
uv sync

# 2. (optional) real hosted embeddings — free Cohere trial key, no card
cp .env.example .env          # then paste COHERE_API_KEY=...
# with no key it transparently falls back to the local model

# 3. build the index incrementally from SQuAD, then use it
uv run freshet ingest --limit-docs 50
uv run freshet query "Which NFL team won Super Bowl 50?"
uv run freshet eval                       # recall@k / MRR, recorded
uv run freshet ask "Who won Super Bowl 50?"   # grounded answer + citations + groundedness
uv run freshet faithfulness --limit 8     # LLM-judge groundedness over the dataset
uv run freshet status                     # counts, freshness, metrics
uv run freshet simulate-change --op edit  # demo: re-embeds only the changed doc

# 4. find the best retrieval config (free, local embeddings)
uv run freshet sweep --chunk-sizes 128 256 512 --k 1 3 5

# 5. optional extras
uv sync --extra dashboard && uv run freshet dashboard          # Streamlit
uv sync --extra orchestration && uv run dagster dev            # Dagster UI
```

## Design decisions

- **DuckDB for metadata, LanceDB for vectors.** Lineage and freshness are SQL questions; vector search is not. Splitting them keeps each tool doing what it's good at and makes lineage queryable.
- **Run-level fallback, never per-call.** If Cohere fails its preflight check the *whole run* uses the local model; a mid-run failure raises instead of silently switching, because mixing a 1024-dim and a 384-dim space in one index corrupts retrieval. A model change requires a rebuild (enforced by a dimension guard).
- **Sweep locally, apply hosted.** Config search runs on the free local model so tuning costs nothing; the winning config is then applied with the hosted provider.
- **Lean core, optional extras.** Streamlit and Dagster are optional dependency groups — the core library and CLI install without them.

## Testing

```bash
uv run pytest        # 44 tests
uv run ruff check src tests
```

Tests prove the load-bearing invariants offline (deterministic fake embedder): a second
identical run re-embeds nothing, an edited doc re-embeds only itself, a deleted doc's
vectors are purged with no orphans, retrieval returns the gold doc, and the hosted
boundary retries 429s / gives up on 5xx / never retries a 401.

## Stack

Python 3.12 · DuckDB · LanceDB · fastembed (local embeddings) · Cohere (hosted embeddings + `command-a-03-2025` chat) · httpx · Dagster · Streamlit · uv · ruff · pytest. Docker-free, local-first, zero-budget.

