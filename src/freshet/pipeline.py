"""The ingestion run: detect changes -> purge -> embed only what moved -> index.

Upsert is modeled as delete-then-add: a changed doc's old vectors are purged
(via lineage) before its new vectors are written, so the index never accumulates
stale vectors. Unchanged docs are skipped entirely — that's the whole point.
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunk import chunk_text
from .config import Config
from .control_plane import ControlPlane, utcnow
from .embedding.base import EmbeddingProvider
from .index import VectorIndex
from .ingest import SourceDoc, content_hash, detect_changes


@dataclass
class RunReport:
    new: int
    changed: int
    unchanged: int
    deleted: int
    docs_embedded: int
    chunks_embedded: int
    vectors_added: int
    vectors_deleted: int
    provider: str
    model: str


class IngestPipeline:
    def __init__(self, cfg: Config, cp: ControlPlane, index: VectorIndex, embedder: EmbeddingProvider):
        self.cfg = cfg
        self.cp = cp
        self.index = index
        self.embedder = embedder

    def run(self, corpus: list[SourceDoc]) -> RunReport:
        changes = detect_changes(corpus, self.cp.active_hashes())

        vectors_deleted = 0
        for doc_id in changes.deleted:
            vectors_deleted += self._purge_doc(doc_id)
            self.cp.mark_deleted(doc_id)

        chunks_embedded = 0
        vectors_added = 0
        for doc in changes.to_index:
            vectors_deleted += self._purge_doc(doc.doc_id)  # no-op for brand-new docs
            self.cp.upsert_document(
                doc.doc_id, doc.source_uri, content_hash(doc.text), len(doc.text), doc.source_modified_at
            )
            n_vecs, n_chunks = self._embed_and_index(doc)
            vectors_added += n_vecs
            chunks_embedded += n_chunks

        return RunReport(
            new=len(changes.new),
            changed=len(changes.changed),
            unchanged=len(changes.unchanged),
            deleted=len(changes.deleted),
            docs_embedded=len(changes.to_index),
            chunks_embedded=chunks_embedded,
            vectors_added=vectors_added,
            vectors_deleted=vectors_deleted,
            provider=self.embedder.name,
            model=self.embedder.model,
        )

    def _purge_doc(self, doc_id: str) -> int:
        vec_ids = self.cp.clear_doc_lineage(doc_id)
        self.index.delete_vectors(vec_ids)
        return len(vec_ids)

    def _embed_and_index(self, doc: SourceDoc) -> tuple[int, int]:
        texts = chunk_text(doc.text, self.cfg.chunk.size, self.cfg.chunk.overlap)
        if not texts:
            self.cp.mark_indexed(doc.doc_id, self.embedder.name, self.embedder.model)
            return 0, 0

        result = self.embedder.embed_documents(texts)
        self.cp.record_embed_metric(
            result.provider, result.model, "document", len(texts),
            result.latency_ms, result.status, result.http_status, result.retries,
        )

        # Enforce the single-model index invariant: a provider/model change shows up
        # as a dimension mismatch and must trigger a rebuild, never a mixed index.
        existing_dim = self.index.dim()
        if existing_dim is not None and existing_dim != result.dim:
            raise ValueError(
                f"index dim {existing_dim} != embedder dim {result.dim} "
                f"({result.provider}/{result.model}); a model change requires an index rebuild"
            )

        now = utcnow()
        chunk_rows, vector_rows, index_rows = [], [], []
        for i, (text, vec) in enumerate(zip(texts, result.vectors)):
            chunk_id = f"{doc.doc_id}::{i}"
            chunk_rows.append({
                "chunk_id": chunk_id, "doc_id": doc.doc_id, "chunk_index": i,
                "text": text, "content_hash": content_hash(text), "created_at": now,
            })
            vector_rows.append({
                "vector_id": chunk_id, "chunk_id": chunk_id, "doc_id": doc.doc_id,
                "provider": result.provider, "model": result.model, "dim": result.dim, "created_at": now,
            })
            index_rows.append({
                "vector_id": chunk_id, "chunk_id": chunk_id, "doc_id": doc.doc_id, "text": text, "vector": vec,
            })

        self.index.add(index_rows)
        self.cp.insert_chunks(chunk_rows)
        self.cp.insert_vectors(vector_rows)
        self.cp.mark_indexed(doc.doc_id, self.embedder.name, self.embedder.model)
        return len(vector_rows), len(chunk_rows)
