"""Streamlit UI: `freshet dashboard` (or `streamlit run .../dashboard/app.py`).

Reads the DuckDB control plane and renders pipeline health, freshness, eval
trend, the embedding-boundary metrics, and the config-sweep leaderboard.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from freshet.config import Config
from freshet.control_plane import ControlPlane
from freshet.dashboard import data


def main() -> None:
    st.set_page_config(page_title="Freshet", layout="wide")
    cfg = Config.from_env()
    cp = ControlPlane(cfg.duckdb_path)

    st.title("Freshet — RAG data infrastructure health")
    st.caption(f"control plane: {cfg.duckdb_path}")

    h = data.health(cp)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active docs", h["active_docs"])
    c2.metric("Deleted docs", h["deleted_docs"])
    c3.metric("Chunks", h["chunks"])
    c4.metric("Vectors", h["vectors"])

    st.subheader("Freshness")
    fr = data.freshness(cp, cfg.freshness_sla_seconds)
    st.metric(f"Stale docs (> {fr['sla_seconds']}s SLA)", fr["stale_count"])
    if fr["stale"]:
        st.dataframe(pd.DataFrame(fr["stale"]), use_container_width=True)

    st.subheader("Eval trend (recall@k / MRR over time)")
    eh = data.eval_history(cp)
    if eh:
        df = pd.DataFrame(eh)
        st.line_chart(df.set_index("created_at")[["recall_at_k", "mrr"]])
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No eval runs yet — run `freshet eval`.")

    st.subheader("Embedding boundary (hosted vs fallback, latency, retries)")
    em = data.embed_metrics(cp)
    if em:
        st.dataframe(pd.DataFrame(em), use_container_width=True)
    else:
        st.info("No embed metrics yet — run `freshet ingest`.")

    st.subheader("Config sweep leaderboard")
    sl = data.sweep_leaderboard(cp)
    if sl:
        df = pd.DataFrame(sl)
        df["config"] = df.apply(lambda r: f"{r['chunk_size']}/{r['overlap']}/k{r['k']}", axis=1)
        st.bar_chart(df.head(10).set_index("config")[["recall_at_k"]])
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No sweep runs yet — run `freshet sweep`.")

    cp.close()


if __name__ == "__main__":
    main()
