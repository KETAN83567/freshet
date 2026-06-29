# Freshet

**RAG data infrastructure that treats the retrieval index as engineered, observable data — not a one-shot embedding script.**

Most RAG demos embed a folder of documents once and call it done. Freshet is the
data-engineering counterpart: a corpus that *changes* is ingested incrementally,
re-embedded only where it changed, served from a vector index with a **freshness
SLA**, traced **source document → chunk → vector** with full lineage, governed for
**deletion/purge propagation**, and continuously **evaluated** so retrieval quality
is a monitored metric rather than a vibe.

Embeddings run against a **real hosted API** (Cohere free tier) over a genuine
network boundary — API-key auth, rate limits, latency, and 5xx/429 failures that
have to be engineered around (timeouts, exponential backoff, batch sizing,
observability). A local embedding model (`fastembed`, CPU) is the **fallback**,
selected by a preflight health check when the service or key is unavailable — so
the repo still runs end-to-end with **zero accounts**, while demonstrating real
managed-service integration when a key is present.

## Why this project

2026 hiring signal (researched, not assumed): AI/LLM-infrastructure-adjacent skills
— vector databases, RAG, AI infrastructure — are the fastest-rising area in tech
postings, while a batch warehouse stack is now baseline. The differentiating move is
to bring real data-engineering rigor (incrementality, freshness, lineage, eval-as-
monitoring, governance-by-design) to the AI-serving layer. Freshet is that
demonstration.

Sibling project: [PulseDB](https://github.com/KETAN83567/pulsedb) — a local-first
batch analytics warehouse (dlt → DuckDB → dbt → Dagster). Freshet deliberately
covers the ground PulseDB does not: real-time/AI-serving data infrastructure.

## Constraints (deliberate)

- **Zero budget** — free / open-source / free-tier services only.
- **Docker-free, local-first** — runs on a laptop. The hosted embedding API is
  *optional*: with no key it falls back to a local model, so it still runs with no
  cloud account. One real managed-service boundary is deliberate, not incidental.
- Mirrors PulseDB's philosophy so the two read as a coherent body of work.

## Status

**Pre-architecture.** The architecture is being designed before any pipeline code is
written. This README states intent only; component design is intentionally not fixed
yet.

