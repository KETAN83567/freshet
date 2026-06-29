"""LanceDB vector index.

Stores the actual float vectors (the control plane stores only their lineage).
Embedded and file-based — no server, no Docker. The pipeline drives writes as
delete-then-add: on a doc change/delete, the control plane hands back the
vector_ids to remove, then the new vectors (if any) are added.

The index is single-model by construction: its vector column has one fixed
dimension, so a provider/model change (e.g. local 384-dim -> Cohere 1024-dim)
requires a rebuild rather than a mixed-space index. That constraint is enforced
naturally by LanceDB's schema and surfaced as a clear error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import lancedb


def _quote_ids(ids: Sequence[str]) -> str:
    # vector_ids are internally generated (doc_id::chunk_index); escape quotes defensively.
    return ", ".join("'" + str(i).replace("'", "''") + "'" for i in ids)


class VectorIndex:
    def __init__(self, path: Path | str, table_name: str = "chunks", metric: str = "cosine"):
        self.db = lancedb.connect(str(path))
        self.table_name = table_name
        self.metric = metric

    def _open(self):
        if self.table_name in self.db.list_tables().tables:
            return self.db.open_table(self.table_name)
        return None

    def add(self, rows: list[dict]) -> None:
        """rows: {vector_id, chunk_id, doc_id, text, vector}. Creates the table
        (inferring schema, incl. vector dim) on first add."""
        if not rows:
            return
        table = self._open()
        if table is None:
            self.db.create_table(self.table_name, data=rows)
        else:
            table.add(rows)

    def delete_vectors(self, vector_ids: Sequence[str]) -> None:
        table = self._open()
        if table is None or not vector_ids:
            return
        table.delete(f"vector_id IN ({_quote_ids(vector_ids)})")

    def search(self, query_vector: Sequence[float], k: int = 5) -> list[dict]:
        """Nearest chunks to a query vector, each with its `_distance`."""
        table = self._open()
        if table is None:
            return []
        return table.search(list(query_vector)).metric(self.metric).limit(k).to_list()

    def count(self) -> int:
        table = self._open()
        return table.count_rows() if table is not None else 0

    def dim(self) -> int | None:
        """Fixed vector dimension of the index, or None if not yet created."""
        table = self._open()
        if table is None:
            return None
        field = table.schema.field("vector")
        return getattr(field.type, "list_size", None)
