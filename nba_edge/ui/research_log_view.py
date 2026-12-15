"""The research log table (System Status tab and the Research Log page in the Research Centre)."""

from __future__ import annotations

import streamlit as st

from nba_edge import experiments as EX

VERDICT_LABEL = {"better": "Challenger better", "worse": "Challenger worse",
                 "no_clear_difference": "No clear difference", "too_few_games": "Too few games to judge"}
CAPTION = ("Every model idea is tested as an experiment: both models are fitted only on earlier games and scored on "
           "the same unseen games. 'Challenger better' means the 95% interval of the score difference is entirely "
           "below zero: Brier score for yes/no chances, average miss (MAE) for points. Recording only: no "
           "experiment changes the live models.")


def research_log(summary: bool = False) -> None:
    st.caption(CAPTION)
    log = EX.load()
    if log.empty:
        st.caption("No experiments yet.")
        return
    if summary:
        latest = log[log["status"] == "done"].drop_duplicates(["sport", "market", "challenger"])
        counts = latest["verdict"].map(VERDICT_LABEL).value_counts()
        with st.container(horizontal=True):
            st.metric("Experiments run", f"{len(log):,}", border=True)
            for label in VERDICT_LABEL.values():
                st.metric(label, int(counts.get(label, 0)), border=True,
                          help="Latest result for each model idea and market.")
    view = log.assign(verdict=log["verdict"].map(VERDICT_LABEL).fillna(log["status"]))[
        ["experiment_id", "sport", "market", "hypothesis", "baseline", "challenger", "n_test", "metric",
         "baseline_score", "challenger_score", "score_diff", "verdict", "data_start", "data_end", "code_version"]]
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={"experiment_id": "ID", "n_test": "Test games", "metric": "Score",
                                "baseline_score": st.column_config.NumberColumn("Baseline", format="%.4f"),
                                "challenger_score": st.column_config.NumberColumn("Challenger", format="%.4f"),
                                "score_diff": st.column_config.NumberColumn("Difference", format="%+.4f")})
