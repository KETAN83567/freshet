"""Dagster wiring loads and exposes the expected asset graph + schedule.

Skipped unless the `orchestration` extra is installed (dagster present).
Materialization itself is exercised via `dagster dev`, not the unit suite."""

import pytest

pytest.importorskip("dagster")

from dagster import Definitions  # noqa: E402

from freshet.orchestration import (  # noqa: E402
    corpus,
    daily_refresh,
    defs,
    eval_metrics,
    retrieval_index,
)


def test_asset_graph_and_schedule_are_wired():
    names = set()
    for a in (corpus, retrieval_index, eval_metrics):
        names |= {k.path[-1] for k in a.keys}
    assert names == {"corpus", "retrieval_index", "eval_metrics"}

    assert daily_refresh.name == "daily_refresh"
    assert daily_refresh.cron_schedule == "0 6 * * *"
    assert isinstance(defs, Definitions)
