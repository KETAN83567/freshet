"""End-to-end slice: ingest -> change-detect -> embed-only-changed -> index ->
retrieve -> eval. Uses a deterministic bag-of-words fake embedder so the
incremental-reembed and purge invariants are provable without a network or model.
"""

import hashlib

import pytest

from freshet.config import Config
from freshet.control_plane import ControlPlane
from freshet.embedding.base import EmbedResult
from freshet.eval import EvalQuery, run_eval
from freshet.index import VectorIndex
from freshet.ingest import SourceDoc
from freshet.pipeline import IngestPipeline
from freshet.retrieval import Retriever

DIM = 32


def _slot(token: str) -> int:
    return int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "big") % DIM


class FakeEmbedder:
    """Deterministic normalized bag-of-words vectors; counts calls so a test can
    assert how many docs were (re)embedded."""

    name = "fake"
    model = "fake-bow-32"

    def __init__(self):
        self.doc_calls = 0
        self.query_calls = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for tok in text.lower().split():
            v[_slot(tok)] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        self.doc_calls += 1
        return EmbedResult([self._vec(t) for t in texts], self.name, self.model, DIM, 0.0)

    def embed_query(self, text):
        self.query_calls += 1
        return EmbedResult([self._vec(text)], self.name, self.model, DIM, 0.0)

    def healthcheck(self):
        return True


def base_corpus():
    return [
        SourceDoc("ml", "machine learning models train on data to make predictions"),
        SourceDoc("db", "databases store and query structured records efficiently"),
        SourceDoc("net", "networking protocols route packets across the internet"),
        SourceDoc("cook", "baking bread requires flour water yeast and salt"),
    ]


@pytest.fixture
def stack(tmp_path):
    cfg = Config(data_dir=tmp_path)
    cp = ControlPlane(cfg.duckdb_path)
    index = VectorIndex(cfg.lancedb_path)
    emb = FakeEmbedder()
    yield cfg, cp, index, emb
    cp.close()


def test_first_run_indexes_everything(stack):
    cfg, cp, index, emb = stack
    report = IngestPipeline(cfg, cp, index, emb).run(base_corpus())
    assert (report.new, report.changed, report.deleted) == (4, 0, 0)
    assert report.docs_embedded == 4 and report.vectors_added == 4
    assert index.count() == 4 and emb.doc_calls == 4
    assert cp.counts()["vectors"] == 4


def test_second_run_is_incremental_noop(stack):
    cfg, cp, index, emb = stack
    pipe = IngestPipeline(cfg, cp, index, emb)
    pipe.run(base_corpus())
    report = pipe.run(base_corpus())  # identical corpus
    assert report.unchanged == 4
    assert report.docs_embedded == 0 and report.vectors_added == 0
    assert emb.doc_calls == 4  # no new embed calls on the second run
    assert index.count() == 4


def test_changed_doc_reembeds_only_itself(stack):
    cfg, cp, index, emb = stack
    pipe = IngestPipeline(cfg, cp, index, emb)
    pipe.run(base_corpus())

    edited = base_corpus()
    edited[0] = SourceDoc("ml", "deep neural networks are machine learning models for prediction")
    report = pipe.run(edited)

    assert report.changed == 1 and report.docs_embedded == 1
    assert emb.doc_calls == 5  # exactly one additional embed call
    assert index.count() == 4  # old 'ml' vector purged, new one added (net zero)
    assert cp.get_document("ml")["revision"] == 2
    assert len(cp.vector_ids_for_doc("ml")) == 1


def test_deleted_doc_purges_vectors_with_no_orphans(stack):
    cfg, cp, index, emb = stack
    pipe = IngestPipeline(cfg, cp, index, emb)
    pipe.run(base_corpus())

    without_cook = [d for d in base_corpus() if d.doc_id != "cook"]
    report = pipe.run(without_cook)

    assert report.deleted == 1 and report.vectors_deleted == 1
    assert index.count() == 3
    assert cp.vector_ids_for_doc("cook") == []
    assert cp.get_document("cook")["status"] == "deleted"
    # invariant: control-plane vector count and index count stay in lockstep
    assert cp.counts()["vectors"] == index.count() == 3


def test_retrieval_returns_gold_doc(stack):
    cfg, cp, index, emb = stack
    IngestPipeline(cfg, cp, index, emb).run(base_corpus())
    retriever = Retriever(cp, index, emb)
    cases = {
        "how do machine learning models predict": "ml",
        "query structured records in a database": "db",
        "routing packets over the internet": "net",
        "recipe with flour and yeast": "cook",
    }
    for query, gold in cases.items():
        hits = retriever.retrieve(query, k=3)
        assert hits[0].doc_id == gold, f"{query!r} -> {hits[0].doc_id}, expected {gold}"


def test_eval_records_run_and_scores_well(stack):
    cfg, cp, index, emb = stack
    IngestPipeline(cfg, cp, index, emb).run(base_corpus())
    retriever = Retriever(cp, index, emb)
    queries = [
        EvalQuery("how do machine learning models predict", "ml"),
        EvalQuery("query structured records in a database", "db"),
        EvalQuery("routing packets over the internet", "net"),
        EvalQuery("recipe with flour and yeast", "cook"),
    ]
    result = run_eval(queries, k=3, retriever=retriever, cp=cp, notes="slice test")
    assert result.recall_at_k == 1.0
    assert result.mrr == 1.0
    assert cp.con.execute("SELECT count(*) FROM eval_runs").fetchone()[0] == 1
