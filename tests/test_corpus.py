"""Parsing/limit logic for the SQuAD loader, with an inline sample (no network)."""

from freshet.corpus import parse_squad

SAMPLE = {
    "data": [
        {
            "title": "T",
            "paragraphs": [
                {"context": "Alpha context about cats.", "qas": [{"question": "q1", "id": "1"}, {"question": "q2", "id": "2"}]},
                {"context": "Beta context about dogs.", "qas": [{"question": "q3", "id": "3"}]},
            ],
        }
    ]
}


def test_dedupes_docs_and_keeps_query_integrity():
    docs, queries = parse_squad(SAMPLE, limit_docs=10, limit_queries=10)
    assert len(docs) == 2 and len(queries) == 3
    ids = {d.doc_id for d in docs}
    assert all(q.gold_doc_id in ids for q in queries)  # every gold doc is a kept doc


def test_limit_docs_skips_overflow_contexts_and_their_questions():
    docs, queries = parse_squad(SAMPLE, limit_docs=1, limit_queries=10)
    assert len(docs) == 1
    kept = docs[0].doc_id
    assert [q.gold_doc_id for q in queries] == [kept, kept]  # only the kept doc's 2 questions


def test_limit_queries_caps_total():
    _, queries = parse_squad(SAMPLE, limit_docs=10, limit_queries=1)
    assert len(queries) == 1
