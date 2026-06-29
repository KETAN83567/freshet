"""Pure read-side queries for the dashboard.

No streamlit/pandas here on purpose: these return plain Python structures and are
unit-tested. The Streamlit app converts them to frames for display.
"""

from __future__ import annotations

from ..control_plane import ControlPlane


def health(cp: ControlPlane) -> dict[str, int]:
    return cp.counts()


def freshness(cp: ControlPlane, sla_seconds: int) -> dict:
    stale = cp.stale_documents(sla_seconds)
    return {
        "sla_seconds": sla_seconds,
        "stale_count": len(stale),
        "stale": [{"doc_id": s.doc_id, "lag_seconds": round(s.lag_seconds, 1)} for s in stale[:50]],
    }


def eval_history(cp: ControlPlane) -> list[dict]:
    rows = cp.con.execute(
        "SELECT created_at, k, recall_at_k, mrr, n_queries, model FROM eval_runs ORDER BY created_at"
    ).fetchall()
    return [
        {"created_at": r[0], "k": r[1], "recall_at_k": r[2], "mrr": r[3], "n_queries": r[4], "model": r[5]}
        for r in rows
    ]


def embed_metrics(cp: ControlPlane) -> list[dict]:
    rows = cp.con.execute(
        """SELECT provider, status, count(*), round(avg(latency_ms), 1), sum(retries)
             FROM embed_metrics GROUP BY provider, status ORDER BY provider, status"""
    ).fetchall()
    return [
        {"provider": r[0], "status": r[1], "calls": r[2], "avg_latency_ms": r[3], "retries": int(r[4] or 0)}
        for r in rows
    ]


def sweep_leaderboard(cp: ControlPlane, limit: int = 20) -> list[dict]:
    rows = cp.con.execute(
        """SELECT model, chunk_size, overlap, k, recall_at_k, mrr, n_vectors, build_ms
             FROM sweep_runs ORDER BY recall_at_k DESC, mrr DESC LIMIT ?""",
        [limit],
    ).fetchall()
    return [
        {"model": r[0], "chunk_size": r[1], "overlap": r[2], "k": r[3],
         "recall_at_k": r[4], "mrr": r[5], "n_vectors": r[6], "build_ms": r[7]}
        for r in rows
    ]
