"""Real corpus + eval labels from SQuAD dev v1.1.

SQuAD pairs each question with the context paragraph that answers it — which is
exactly a free, public, no-auth ground-truth set for *retrieval* eval: context =
document, question = query, gold = that context's id. Fetched directly over HTTP
(no `datasets` dependency) and cached locally.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx

from .eval import EvalQuery
from .ingest import SourceDoc

SQUAD_DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"


def _doc_id(context: str) -> str:
    return hashlib.sha1(context.encode("utf-8")).hexdigest()[:12]


def parse_squad(data: dict, limit_docs: int, limit_queries: int) -> tuple[list[SourceDoc], list[EvalQuery]]:
    """Pure parse: dedupes identical contexts and keeps queries only for kept docs."""
    docs: dict[str, str] = {}
    queries: list[EvalQuery] = []
    for article in data.get("data", []):
        for para in article.get("paragraphs", []):
            ctx = para["context"]
            did = _doc_id(ctx)
            if did not in docs:
                if len(docs) >= limit_docs:
                    continue  # over the doc cap; skip this context and its questions
                docs[did] = ctx
            for qa in para.get("qas", []):
                if len(queries) >= limit_queries:
                    break
                queries.append(EvalQuery(query=qa["question"], gold_doc_id=did))
    source_docs = [SourceDoc(doc_id=k, text=v, source_uri="squad:dev-v1.1") for k, v in docs.items()]
    return source_docs, queries


def load_squad(cache_dir: Path, limit_docs: int = 150, limit_queries: int = 60) -> tuple[list[SourceDoc], list[EvalQuery]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "squad-dev-v1.1.json"
    if not path.exists():
        resp = httpx.get(SQUAD_DEV_URL, timeout=60, follow_redirects=True)
        resp.raise_for_status()
        path.write_bytes(resp.content)
    data = json.loads(path.read_text(encoding="utf-8"))
    return parse_squad(data, limit_docs, limit_queries)
