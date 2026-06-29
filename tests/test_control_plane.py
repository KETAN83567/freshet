from datetime import timedelta

from freshet.control_plane import ControlPlane, utcnow


def make_cp(tmp_path):
    return ControlPlane(tmp_path / "cp.duckdb")


def test_new_document_is_unindexed_and_listed_active(tmp_path):
    with make_cp(tmp_path) as cp:
        cp.upsert_document("d1", "mem://d1", "hashA", n_chars=100, source_modified_at=utcnow())
        doc = cp.get_document("d1")
        assert doc["status"] == "active"
        assert doc["revision"] == 1
        assert doc["last_indexed_at"] is None
        assert cp.active_hashes() == {"d1": "hashA"}
        assert cp.counts()["active_docs"] == 1


def test_content_change_bumps_revision_and_resets_freshness(tmp_path):
    with make_cp(tmp_path) as cp:
        cp.upsert_document("d1", "mem://d1", "hashA", 100, utcnow())
        cp.mark_indexed("d1", provider="local", model="bge")
        assert cp.get_document("d1")["last_indexed_at"] is not None

        cp.upsert_document("d1", "mem://d1", "hashB", 120, utcnow())
        doc = cp.get_document("d1")
        assert doc["revision"] == 2
        assert doc["content_hash"] == "hashB"
        # changed doc must read as not-yet-indexed again
        assert doc["last_indexed_at"] is None


def test_lineage_and_purge_roundtrip(tmp_path):
    with make_cp(tmp_path) as cp:
        cp.upsert_document("d1", "mem://d1", "hashA", 100, utcnow())
        now = utcnow()
        cp.insert_chunks([
            {"chunk_id": "d1::0", "doc_id": "d1", "chunk_index": 0, "text": "a", "content_hash": "ca", "created_at": now},
            {"chunk_id": "d1::1", "doc_id": "d1", "chunk_index": 1, "text": "b", "content_hash": "cb", "created_at": now},
        ])
        cp.insert_vectors([
            {"vector_id": "v0", "chunk_id": "d1::0", "doc_id": "d1", "provider": "local", "model": "bge", "dim": 384, "created_at": now},
            {"vector_id": "v1", "chunk_id": "d1::1", "doc_id": "d1", "provider": "local", "model": "bge", "dim": 384, "created_at": now},
        ])

        assert sorted(cp.vector_ids_for_doc("d1")) == ["v0", "v1"]
        assert cp.docs_for_vectors(["v0", "v1"]) == {"v0": "d1", "v1": "d1"}

        removed = cp.clear_doc_lineage("d1")
        assert sorted(removed) == ["v0", "v1"]
        assert cp.vector_ids_for_doc("d1") == []
        assert cp.counts()["chunks"] == 0
        assert cp.counts()["vectors"] == 0


def test_stale_documents_respects_sla(tmp_path):
    with make_cp(tmp_path) as cp:
        # changed 2h ago, never indexed -> stale under a 1h SLA
        cp.upsert_document("old", "mem://old", "h", 10, utcnow() - timedelta(hours=2))
        # changed just now -> within SLA, not stale
        cp.upsert_document("fresh", "mem://fresh", "h", 10, utcnow())
        stale = cp.stale_documents(sla_seconds=3600)
        ids = {s.doc_id for s in stale}
        assert "old" in ids
        assert "fresh" not in ids
        assert next(s for s in stale if s.doc_id == "old").lag_seconds > 3600


def test_meta_set_get_upsert(tmp_path):
    with make_cp(tmp_path) as cp:
        assert cp.get_meta("limit_docs") is None
        assert cp.get_meta("limit_docs", "150") == "150"
        cp.set_meta("limit_docs", 25)  # non-str coerced
        assert cp.get_meta("limit_docs") == "25"
        cp.set_meta("limit_docs", 40)  # upsert
        assert cp.get_meta("limit_docs") == "40"


def test_metrics_and_eval_run_persist(tmp_path):
    with make_cp(tmp_path) as cp:
        cp.record_embed_metric("cohere", "embed-english-v3.0", "document", 64, 123.4, "ok", http_status=200)
        cp.record_embed_metric("cohere", "embed-english-v3.0", "document", 64, 0.0, "fallback", retries=4, error="429")
        cp.record_eval_run("run1", "local", "bge", k=5, n_queries=20, recall_at_k=0.8, mrr=0.6, params={"chunk": 512})
        assert cp.con.execute("SELECT count(*) FROM embed_metrics").fetchone()[0] == 2
        assert cp.con.execute("SELECT recall_at_k FROM eval_runs WHERE run_id='run1'").fetchone()[0] == 0.8
