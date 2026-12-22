import json

import pandas as pd
import streamlit as st

from nba_edge import collection
from nba_edge import sportybet_names as N
from nba_edge.ui import ghana

st.caption("Is NBA EDGE AI collecting genuinely time-aligned evidence? Every prediction should have bookmaker odds "
           "captured at or before its prediction time, a closing price before tipoff and a verified final result. "
           "Nothing here is a betting recommendation.")

c = collection.coverage()
with st.container(horizontal=True):
    st.metric("Upcoming fixtures (48 h)", c["upcoming_fixtures_48h"], border=True)
    st.metric("With odds before prediction", c["fixtures_with_odds_before_prediction"], border=True)
    st.metric("Valid decision-time odds", c["predictions_with_decision_odds"], border=True)
    st.metric("Missing decision-time odds", c["predictions_without_decision_odds"], border=True)
    st.metric("Valid closing odds", c["predictions_with_closing_odds"], border=True)
    st.metric("Snapshots after prediction", c["snapshots_after_prediction"], border=True)
with st.container(horizontal=True):
    st.metric("Stale bookmaker feeds (upcoming)", c["stale_bookmaker_feeds_upcoming"], border=True)
    st.metric("Unmatched market events", c["unmatched_market_events"], border=True)
    st.metric("Awaiting verified results", c["awaiting_results"], border=True)
    st.metric("Eligible for settlement", c["eligible_for_settlement"], border=True)
    st.metric("Settled", c["settled"], border=True)

st.subheader("Evidence coverage", divider="orange")
cov = pd.DataFrame([
    {"measure": "Predictions with valid decision-time odds", "percent": c["pct_decision_odds"]},
    {"measure": "Predictions with valid closing odds", "percent": c["pct_closing_odds"]},
    {"measure": "Complete two-sided moneyline at decision time", "percent": c["pct_complete_two_sided_decision_moneyline"]},
    {"measure": "Predictions with verified final results", "percent": c["pct_verified_results"]},
])
st.dataframe(cov, hide_index=True, width="stretch", alt="Evidence coverage",
             column_config={"percent": st.column_config.ProgressColumn("Coverage", min_value=0, max_value=100,
                                                                       format="%.1f%%")})
st.markdown(f"**Eligible model-versus-market observations:** {c['eligible_observations']} "
            f"(settled, with complete decision-time and closing moneyline from the same bookmaker, one per game). "
            f"Conclusions require at least {c['min_sample']}; no claim of model superiority is made before then. "
            "Full breakdown: **Market Evidence** page.")

st.subheader("Upcoming fixtures - readiness", divider="orange")
ready = collection.fixture_readiness_table()
if ready.empty:
    st.caption("No scheduled fixture tips off in the next 24 hours.")
else:
    st.caption("Ready only when the model exists, fresh complete moneyline odds were captured within the decision "
               "window, and both teams' results are up to date.")
    ready = ready.assign(matchup=ready["matchup"].map(N.home_first), tipoff_utc=ghana.times(ready["tipoff_utc"]),
                         latest_capture_utc=ghana.times(ready["latest_capture_utc"]))
    st.dataframe(ready[["game_id", "matchup", "tipoff_utc", "status", "problem", "bookmakers_ready",
                        "latest_capture_utc"]], hide_index=True, width="stretch", alt="Fixture readiness",
                 column_config={"tipoff_utc": "Tip-off (Ghana)", "latest_capture_utc": "Latest odds (Ghana)"})

st.subheader("Prediction-by-prediction evidence", divider="orange")
t = collection.prediction_status_table()
if t.empty:
    st.caption("No saved predictions yet.")
else:
    t = t.assign(game=t["game"].map(N.home_first), prediction_time_utc=ghana.times(t["prediction_time_utc"]))
    st.dataframe(t[["prediction_id", "game", "game_date_et", "prediction_time_utc", "decision_odds", "closing_odds",
                    "result_status", "status", "model_version"]], hide_index=True, width="stretch", height=420,
                 alt="Prediction evidence status",
                 column_config={"prediction_id": "Prediction", "game": "Game", "game_date_et": "US game date",
                                "prediction_time_utc": "Predicted (Ghana)", "decision_odds": "Decision odds",
                                "closing_odds": "Closing odds", "result_status": "Result status"})

st.subheader("Source health", divider="orange")
h = collection.source_health()
st.dataframe(h.assign(**{c: ghana.times(h[c]) for c in ("last_success_utc", "last_failure_utc")}),
             hide_index=True, width="stretch", alt="Source health",
             column_config={"last_success_utc": "Last success (Ghana)", "last_failure_utc": "Last failure (Ghana)",
                            "last_response_ms": "Last response (ms)"})
if h["status"].str.startswith("unavailable").any():
    st.warning("At least one source's latest attempt failed. Existing data is kept; nothing is fabricated.",
               icon=":material/warning:")

st.subheader("Recent pipeline runs", divider="gray")
runs = collection.last_runs()
if runs.empty:
    st.caption("No pipeline runs yet.")
else:
    st.dataframe(runs, hide_index=True, width="stretch", alt="Pipeline runs")
    from nba_edge.db import read_sql
    rid = st.selectbox("Run details", runs["run_id"].tolist(), key="dc_run", width=160)
    ops = read_sql("SELECT seq, operation, source, status, started_at_utc, completed_at_utc, duration_ms, attempts, "
                   "records_received, records_processed, records_rejected, error, details_json "
                   "FROM pipeline_operations WHERE run_id=? ORDER BY seq", (int(rid),))
    st.dataframe(ops.drop(columns=["details_json"]), hide_index=True, width="stretch", alt="Run operations")
    with st.expander("Operation details (JSON)", icon=":material/data_object:"):
        for r in ops.itertuples():
            st.markdown(f"**{r.seq}. {r.operation}**")
            st.json(json.loads(r.details_json or "{}"), expanded=False)
