"""Dashboard read-side queries against a populated temp control plane."""

from datetime import timedelta

from freshet.control_plane import ControlPlane, utcnow
from freshet.dashboard import data


def _populate(tmp_path) -> ControlPlane:
    cp = ControlPlane(tmp_path / "cp.duckdb")
    cp.upsert_document("d1", "u", "h", 100, utcnow())
    cp.upsert_document("old", "u", "h2", 100, utcnow() - timedelta(hours=2))  # stale
    cp.record_embed_metric("cohere", "embed-english-v3.0", "document", 10, 350.0, "ok", http_status=200)
    cp.record_embed_metric("cohere", "embed-english-v3.0", "document", 0, 0.0, "fallback", retries=4, error="429")
    cp.record_eval_run("r1", "cohere", "embed-english-v3.0", k=5, n_queries=20, recall_at_k=0.9, mrr=0.8)
    cp.record_sweep_run("bge", 256, 32, 5, 0.975, 0.82, 40, 196, 8500.0)
    cp.record_sweep_run("bge", 512, 32, 5, 0.95, 0.79, 40, 105, 7100.0)
    return cp


def test_health_and_freshness(tmp_path):
    cp = _populate(tmp_path)
    assert data.health(cp)["active_docs"] == 2
    fr = data.freshness(cp, sla_seconds=3600)
    assert fr["stale_count"] == 1
    assert fr["stale"][0]["doc_id"] == "old"
    cp.close()


def test_eval_and_embed_metrics(tmp_path):
    cp = _populate(tmp_path)
    eh = data.eval_history(cp)
    assert len(eh) == 1 and eh[0]["recall_at_k"] == 0.9
    em = data.embed_metrics(cp)
    statuses = {r["status"] for r in em}
    assert statuses == {"ok", "fallback"}  # boundary observability shows both
    cp.close()


def test_sweep_leaderboard_is_ranked(tmp_path):
    cp = _populate(tmp_path)
    lb = data.sweep_leaderboard(cp)
    assert [r["chunk_size"] for r in lb] == [256, 512]  # ranked by recall desc
    assert lb[0]["recall_at_k"] == 0.975
    cp.close()
