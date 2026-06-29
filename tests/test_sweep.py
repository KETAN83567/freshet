"""Sweep aggregation + orchestration, with a deterministic fake embedder."""

import hashlib

from freshet.embedding.base import EmbedResult
from freshet.eval import EvalQuery
from freshet.ingest import SourceDoc
from freshet.sweep import SweepPoint, _metrics, run_sweep

DIM = 16


class FakeEmbedder:
    name = "fake"
    model = "fake"

    def _vec(self, text):
        v = [0.0] * DIM
        for tok in text.lower().split():
            v[int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "big") % DIM] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return EmbedResult([self._vec(t) for t in texts], self.name, self.model, DIM, 0.0)

    def embed_query(self, text):
        return EmbedResult([self._vec(text)], self.name, self.model, DIM, 0.0)

    def healthcheck(self):
        return True


def test_metrics_at_k():
    assert _metrics(["a", "b", "c"], "b", 3) == (1, 0.5)
    assert _metrics(["a", "b", "c"], "a", 3) == (1, 1.0)
    assert _metrics(["a", "b", "c"], "z", 3) == (0, 0.0)
    assert _metrics(["a", "b", "c"], "c", 2) == (0, 0.0)  # gold below the k cutoff


def test_run_sweep_produces_ranked_results(tmp_path):
    corpus = [
        SourceDoc("ml", "machine learning models predict outcomes from data"),
        SourceDoc("cook", "bread needs flour water yeast and salt"),
    ]
    queries = [
        EvalQuery("machine learning prediction from data", "ml"),
        EvalQuery("recipe with flour and yeast", "cook"),
    ]
    points = [SweepPoint("fake", 256, 64), SweepPoint("fake", 128, 32)]

    results = run_sweep(points, [1, 2], corpus, queries, embedder_for=lambda m: FakeEmbedder(), work_dir=tmp_path)

    assert len(results) == len(points) * 2  # one row per (point, k)
    assert results == sorted(results, key=lambda r: (r.recall_at_k, r.mrr), reverse=True)
    assert results[0].recall_at_k == 1.0  # this toy corpus is separable
