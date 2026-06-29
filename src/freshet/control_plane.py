"""The DuckDB control plane.

This is Freshet's source of truth for *metadata*, not vectors. It holds:
  - documents  : the ingestion manifest (content hash, revision, freshness state)
  - chunks     : doc -> chunk lineage
  - vectors    : chunk -> vector lineage (the float vectors themselves live in
                 LanceDB, keyed by vector_id)
  - embed_metrics : per-call observability for the hosted embedding boundary
  - eval_runs  : retrieval-quality history, so eval is a tracked metric over time

Reusing DuckDB (the engine behind the sibling PulseDB project) keeps lineage and
freshness queryable with plain SQL.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import duckdb


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class StaleDoc:
    doc_id: str
    source_modified_at: datetime
    last_indexed_at: datetime | None
    lag_seconds: float


_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id             TEXT PRIMARY KEY,
    source_uri         TEXT,
    content_hash       TEXT NOT NULL,
    n_chars            INTEGER NOT NULL,
    revision           INTEGER NOT NULL DEFAULT 1,
    status             TEXT NOT NULL DEFAULT 'active',   -- 'active' | 'deleted'
    first_seen_at      TIMESTAMPTZ NOT NULL,
    source_modified_at TIMESTAMPTZ NOT NULL,
    last_indexed_at    TIMESTAMPTZ,
    embed_provider     TEXT,
    embed_model        TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL,
    chunk_index  INTEGER NOT NULL,
    text         TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS vectors (
    vector_id  TEXT PRIMARY KEY,
    chunk_id   TEXT NOT NULL,
    doc_id     TEXT NOT NULL,
    provider   TEXT NOT NULL,
    model      TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);

CREATE SEQUENCE IF NOT EXISTS embed_metrics_seq;
CREATE TABLE IF NOT EXISTS embed_metrics (
    id          BIGINT PRIMARY KEY DEFAULT nextval('embed_metrics_seq'),
    ts          TIMESTAMPTZ NOT NULL,
    provider    TEXT NOT NULL,
    model       TEXT NOT NULL,
    kind        TEXT NOT NULL,        -- 'document' | 'query'
    n_texts     INTEGER NOT NULL,
    latency_ms  DOUBLE NOT NULL,
    status      TEXT NOT NULL,        -- 'ok' | 'error' | 'fallback'
    http_status INTEGER,
    retries     INTEGER NOT NULL DEFAULT 0,
    error       TEXT
);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id      TEXT PRIMARY KEY,
    created_at  TIMESTAMPTZ NOT NULL,
    provider    TEXT NOT NULL,
    model       TEXT NOT NULL,
    k           INTEGER NOT NULL,
    n_queries   INTEGER NOT NULL,
    recall_at_k DOUBLE NOT NULL,
    mrr         DOUBLE NOT NULL,
    params      TEXT,
    notes       TEXT
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS faithfulness_runs (
    run_id        TEXT PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL,
    model         TEXT NOT NULL,
    n_queries     INTEGER NOT NULL,
    mean_score    DOUBLE NOT NULL,
    grounded_rate DOUBLE NOT NULL,
    answer_rate   DOUBLE NOT NULL,
    notes         TEXT
);

CREATE SEQUENCE IF NOT EXISTS sweep_runs_seq;
CREATE TABLE IF NOT EXISTS sweep_runs (
    id          BIGINT PRIMARY KEY DEFAULT nextval('sweep_runs_seq'),
    ts          TIMESTAMPTZ NOT NULL,
    model       TEXT NOT NULL,
    chunk_size  INTEGER NOT NULL,
    overlap     INTEGER NOT NULL,
    k           INTEGER NOT NULL,
    recall_at_k DOUBLE NOT NULL,
    mrr         DOUBLE NOT NULL,
    n_queries   INTEGER NOT NULL,
    n_vectors   INTEGER NOT NULL,
    build_ms    DOUBLE NOT NULL
);
"""


class ControlPlane:
    """Thin SQL access layer over the DuckDB control plane.

    Usable as a context manager. Methods do metadata bookkeeping only; callers
    are responsible for the matching LanceDB writes (the control plane returns the
    vector_ids they need to delete).
    """

    def __init__(self, path: Path | str):
        self.path = str(path)
        self.con = duckdb.connect(self.path)
        self.con.execute(_SCHEMA)

    def __enter__(self) -> "ControlPlane":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.con.close()

    # --- manifest / change detection -------------------------------------

    def active_hashes(self) -> dict[str, str]:
        """doc_id -> content_hash for all active documents (drives change detection)."""
        rows = self.con.execute(
            "SELECT doc_id, content_hash FROM documents WHERE status = 'active'"
        ).fetchall()
        return {doc_id: h for doc_id, h in rows}

    def get_document(self, doc_id: str) -> dict | None:
        cols = [
            "doc_id", "source_uri", "content_hash", "n_chars", "revision", "status",
            "first_seen_at", "source_modified_at", "last_indexed_at",
            "embed_provider", "embed_model",
        ]
        row = self.con.execute(
            f"SELECT {', '.join(cols)} FROM documents WHERE doc_id = ?", [doc_id]
        ).fetchone()
        return dict(zip(cols, row)) if row else None

    def upsert_document(
        self,
        doc_id: str,
        source_uri: str,
        content_hash: str,
        n_chars: int,
        source_modified_at: datetime,
    ) -> None:
        """Insert a new doc or bump revision + reset freshness on a content change.

        last_indexed_at is cleared on change so the doc reads as stale until the
        pipeline re-embeds it.
        """
        now = utcnow()
        self.con.execute(
            """
            INSERT INTO documents
                (doc_id, source_uri, content_hash, n_chars, revision, status,
                 first_seen_at, source_modified_at, last_indexed_at)
            VALUES (?, ?, ?, ?, 1, 'active', ?, ?, NULL)
            ON CONFLICT (doc_id) DO UPDATE SET
                source_uri         = excluded.source_uri,
                content_hash       = excluded.content_hash,
                n_chars            = excluded.n_chars,
                revision           = documents.revision + 1,
                status             = 'active',
                source_modified_at = excluded.source_modified_at,
                last_indexed_at    = NULL
            """,
            [doc_id, source_uri, content_hash, n_chars, now, source_modified_at],
        )

    def mark_indexed(self, doc_id: str, provider: str, model: str) -> None:
        self.con.execute(
            """
            UPDATE documents
               SET last_indexed_at = ?, embed_provider = ?, embed_model = ?
             WHERE doc_id = ?
            """,
            [utcnow(), provider, model, doc_id],
        )

    def mark_deleted(self, doc_id: str) -> None:
        self.con.execute("UPDATE documents SET status = 'deleted' WHERE doc_id = ?", [doc_id])

    # --- lineage ----------------------------------------------------------

    def vector_ids_for_doc(self, doc_id: str) -> list[str]:
        rows = self.con.execute("SELECT vector_id FROM vectors WHERE doc_id = ?", [doc_id]).fetchall()
        return [r[0] for r in rows]

    def docs_for_vectors(self, vector_ids: Iterable[str]) -> dict[str, str]:
        """vector_id -> doc_id, for mapping retrieval hits back to source documents."""
        ids = list(vector_ids)
        if not ids:
            return {}
        placeholders = ", ".join("?" for _ in ids)
        rows = self.con.execute(
            f"SELECT vector_id, doc_id FROM vectors WHERE vector_id IN ({placeholders})", ids
        ).fetchall()
        return {vid: did for vid, did in rows}

    def clear_doc_lineage(self, doc_id: str) -> list[str]:
        """Delete chunk+vector rows for a doc; return the vector_ids that were removed
        (the caller deletes those from LanceDB). Used on both change and delete."""
        vec_ids = self.vector_ids_for_doc(doc_id)
        self.con.execute("DELETE FROM vectors WHERE doc_id = ?", [doc_id])
        self.con.execute("DELETE FROM chunks WHERE doc_id = ?", [doc_id])
        return vec_ids

    def insert_chunks(self, rows: list[dict]) -> None:
        if not rows:
            return
        self.con.executemany(
            """INSERT INTO chunks (chunk_id, doc_id, chunk_index, text, content_hash, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(r["chunk_id"], r["doc_id"], r["chunk_index"], r["text"], r["content_hash"], r["created_at"]) for r in rows],
        )

    def insert_vectors(self, rows: list[dict]) -> None:
        if not rows:
            return
        self.con.executemany(
            """INSERT INTO vectors (vector_id, chunk_id, doc_id, provider, model, dim, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [(r["vector_id"], r["chunk_id"], r["doc_id"], r["provider"], r["model"], r["dim"], r["created_at"]) for r in rows],
        )

    # --- observability ----------------------------------------------------

    def record_embed_metric(
        self,
        provider: str,
        model: str,
        kind: str,
        n_texts: int,
        latency_ms: float,
        status: str,
        http_status: int | None = None,
        retries: int = 0,
        error: str | None = None,
    ) -> None:
        self.con.execute(
            """INSERT INTO embed_metrics
                   (ts, provider, model, kind, n_texts, latency_ms, status, http_status, retries, error)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [utcnow(), provider, model, kind, n_texts, latency_ms, status, http_status, retries, error],
        )

    def record_eval_run(
        self,
        run_id: str,
        provider: str,
        model: str,
        k: int,
        n_queries: int,
        recall_at_k: float,
        mrr: float,
        params: dict | None = None,
        notes: str | None = None,
    ) -> None:
        self.con.execute(
            """INSERT INTO eval_runs
                   (run_id, created_at, provider, model, k, n_queries, recall_at_k, mrr, params, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [run_id, utcnow(), provider, model, k, n_queries, recall_at_k, mrr,
             json.dumps(params or {}), notes],
        )

    def record_sweep_run(
        self,
        model: str,
        chunk_size: int,
        overlap: int,
        k: int,
        recall_at_k: float,
        mrr: float,
        n_queries: int,
        n_vectors: int,
        build_ms: float,
    ) -> None:
        self.con.execute(
            """INSERT INTO sweep_runs
                   (ts, model, chunk_size, overlap, k, recall_at_k, mrr, n_queries, n_vectors, build_ms)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [utcnow(), model, chunk_size, overlap, k, recall_at_k, mrr, n_queries, n_vectors, build_ms],
        )

    def record_faithfulness_run(
        self,
        run_id: str,
        model: str,
        n_queries: int,
        mean_score: float,
        grounded_rate: float,
        answer_rate: float,
        notes: str | None = None,
    ) -> None:
        self.con.execute(
            """INSERT INTO faithfulness_runs
                   (run_id, created_at, model, n_queries, mean_score, grounded_rate, answer_rate, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [run_id, utcnow(), model, n_queries, mean_score, grounded_rate, answer_rate, notes],
        )

    # --- freshness --------------------------------------------------------

    def stale_documents(self, sla_seconds: int) -> list[StaleDoc]:
        """Active docs whose index lags the source by more than the SLA (or were
        never indexed)."""
        rows = self.con.execute(
            """
            SELECT doc_id, source_modified_at, last_indexed_at,
                   epoch(now()) - epoch(source_modified_at) AS lag_seconds
              FROM documents
             WHERE status = 'active'
               AND (last_indexed_at IS NULL OR last_indexed_at < source_modified_at)
               AND (epoch(now()) - epoch(source_modified_at)) > ?
             ORDER BY lag_seconds DESC
            """,
            [sla_seconds],
        ).fetchall()
        return [StaleDoc(doc_id=r[0], source_modified_at=r[1], last_indexed_at=r[2], lag_seconds=float(r[3])) for r in rows]

    def set_meta(self, key: str, value: str) -> None:
        self.con.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            [key, str(value)],
        )

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.con.execute("SELECT value FROM meta WHERE key = ?", [key]).fetchone()
        return row[0] if row else default

    def counts(self) -> dict[str, int]:
        """Quick health snapshot."""
        active = self.con.execute("SELECT count(*) FROM documents WHERE status='active'").fetchone()[0]
        deleted = self.con.execute("SELECT count(*) FROM documents WHERE status='deleted'").fetchone()[0]
        chunks = self.con.execute("SELECT count(*) FROM chunks").fetchone()[0]
        vectors = self.con.execute("SELECT count(*) FROM vectors").fetchone()[0]
        return {"active_docs": active, "deleted_docs": deleted, "chunks": chunks, "vectors": vectors}
