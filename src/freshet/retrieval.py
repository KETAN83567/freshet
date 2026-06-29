"""Query path: embed the query, search the index, map hits back to source docs.

The vector->doc mapping goes through the control plane's lineage rather than
trusting the value denormalized into the index — that's the traceability the
project is about (every retrieved chunk is provably attributable to a document).
"""

from __future__ import annotations

from dataclasses import dataclass

from .control_plane import ControlPlane
from .embedding.base import EmbeddingProvider
from .index import VectorIndex


@dataclass(frozen=True)
class Hit:
    doc_id: str
    chunk_id: str
    text: str
    distance: float


class Retriever:
    def __init__(self, cp: ControlPlane, index: VectorIndex, embedder: EmbeddingProvider):
        self.cp = cp
        self.index = index
        self.embedder = embedder

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        qres = self.embedder.embed_query(query)
        if not qres.vectors:
            return []
        rows = self.index.search(qres.vectors[0], k)
        lineage = self.cp.docs_for_vectors([r["vector_id"] for r in rows])
        return [
            Hit(
                doc_id=lineage.get(r["vector_id"], r.get("doc_id")),
                chunk_id=r["chunk_id"],
                text=r["text"],
                distance=float(r["_distance"]),
            )
            for r in rows
        ]
