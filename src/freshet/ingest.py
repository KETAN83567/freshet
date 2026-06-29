"""Source documents and content-hash change detection.

A pipeline run is given the *current full snapshot* of the corpus. Comparing each
doc's content hash against the manifest classifies it as new / changed / unchanged
/ deleted — which is what lets the pipeline re-embed only what actually moved.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime

from .control_plane import utcnow


@dataclass(frozen=True)
class SourceDoc:
    doc_id: str
    text: str
    source_uri: str = ""
    source_modified_at: datetime = field(default_factory=utcnow)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ChangeSet:
    new: list[SourceDoc]
    changed: list[SourceDoc]
    unchanged: list[str]  # doc_ids
    deleted: list[str]    # doc_ids

    @property
    def to_index(self) -> list[SourceDoc]:
        """Docs that need (re)embedding this run."""
        return self.new + self.changed


def detect_changes(corpus: list[SourceDoc], existing_hashes: dict[str, str]) -> ChangeSet:
    incoming_ids = {d.doc_id for d in corpus}
    new: list[SourceDoc] = []
    changed: list[SourceDoc] = []
    unchanged: list[str] = []
    for d in corpus:
        prev = existing_hashes.get(d.doc_id)
        if prev is None:
            new.append(d)
        elif prev != content_hash(d.text):
            changed.append(d)
        else:
            unchanged.append(d.doc_id)
    deleted = [doc_id for doc_id in existing_hashes if doc_id not in incoming_ids]
    return ChangeSet(new=new, changed=changed, unchanged=unchanged, deleted=deleted)
