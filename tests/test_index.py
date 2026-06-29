"""Exercises the LanceDB index with tiny hand-made vectors (no model needed)."""

from freshet.index import VectorIndex


def _row(vid: str, vec: list[float], doc: str = "d1") -> dict:
    return {"vector_id": vid, "chunk_id": f"{doc}::{vid}", "doc_id": doc, "text": f"text {vid}", "vector": vec}


def make_index(tmp_path) -> VectorIndex:
    return VectorIndex(tmp_path / "lancedb")


def test_empty_index(tmp_path):
    idx = make_index(tmp_path)
    assert idx.count() == 0
    assert idx.dim() is None
    assert idx.search([0.0, 0.0, 0.0, 1.0], k=3) == []


def test_add_count_and_dim(tmp_path):
    idx = make_index(tmp_path)
    idx.add([
        _row("a", [1.0, 0.0, 0.0, 0.0]),
        _row("b", [0.0, 1.0, 0.0, 0.0]),
        _row("c", [0.0, 0.0, 1.0, 0.0]),
    ])
    assert idx.count() == 3
    assert idx.dim() == 4


def test_search_returns_nearest_first(tmp_path):
    idx = make_index(tmp_path)
    idx.add([
        _row("a", [1.0, 0.0, 0.0, 0.0]),
        _row("b", [0.0, 1.0, 0.0, 0.0]),
        _row("c", [0.0, 0.0, 1.0, 0.0]),
    ])
    hits = idx.search([0.9, 0.1, 0.0, 0.0], k=2)
    assert len(hits) == 2
    assert hits[0]["vector_id"] == "a"  # closest by cosine
    assert "_distance" in hits[0]


def test_delete_removes_from_index_and_search(tmp_path):
    idx = make_index(tmp_path)
    idx.add([
        _row("a", [1.0, 0.0, 0.0, 0.0]),
        _row("b", [0.0, 1.0, 0.0, 0.0]),
    ])
    idx.delete_vectors(["a"])
    assert idx.count() == 1
    hits = idx.search([1.0, 0.0, 0.0, 0.0], k=5)
    assert {h["vector_id"] for h in hits} == {"b"}


def test_delete_on_empty_index_is_safe(tmp_path):
    idx = make_index(tmp_path)
    idx.delete_vectors(["nope"])  # no table yet; must not raise
    assert idx.count() == 0
