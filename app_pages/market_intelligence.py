from datetime import date

import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.markets.ingest import load_quotes, open_issues, refresh_status
from nba_edge.markets.intelligence import LABEL, build_alignment, summary_counts
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import data as D
from nba_edge.ui import ghana

st.caption("What NBA EDGE AI predicted, which odds existed when it predicted, and how prices moved afterwards. "
           "Informational only - no bets are placed and nothing here is a betting recommendation.")

res = build_alignment()
c = summary_counts(res)
stt = refresh_status()
iss = open_issues()

with st.container(horizontal=True):
    st.metric("Saved predictions", c["predictions"], border=True)
    st.metric("With decision-time odds", c["with_decision_odds"], border=True,
              help="Odds captured at or before the prediction and fresh at that moment.")
    st.metric("With closing odds", c["with_closing_odds"], border=True,
              help="Last pre-tipoff price within the closing window; only after tipoff.")
    st.metric("With post-prediction odds", c["with_post_prediction_odds"], border=True)
    st.metric("Unmatched market events", iss["external_event_id"].nunique() if len(iss) else 0, border=True)
    st.metric("Latest odds capture (Ghana)",
              kickoff_gh(stt["last_capture_utc"]) if stt["last_capture_utc"] else "—", border=True)

if stt["latest_failed"]:
    st.error(f"The latest odds refresh failed: {stt['latest']['error']}", icon=":material/error:")
if stt["stale"]:
    st.warning(f"Odds are stale (latest capture older than {stt['stale_threshold_minutes']} min). "
               "They are historical prices, not live.", icon=":material/schedule:")
if c["with_decision_odds"] == 0:
    st.info("No saved prediction has decision-time odds yet: every prediction so far was made before any odds were "
            "captured. Refresh odds shortly before predicting (Market Dashboard or `odds refresh`) to create "
            "time-aligned comparisons.", icon=":material/history_toggle_off:")

a = res["assessments"]
st.subheader("Model-market disagreement (home side, moderate or larger)", divider="orange")
st.caption("A disagreement is a difference between the saved model probability and the bookmaker's no-vig "
           "probability. It is not a guaranteed edge or a winning selection.")
if a.empty:
    st.caption("No model-vs-market comparisons yet.")
else:
    dis = a[(a["selection"] == "home") & a["disagreement_class"].isin(["moderate", "large", "very large"])].copy()
    dis["comparison"] = dis["comparison_type"].map(LABEL)
    for c in ("odds_captured_at_utc", "prediction_created_at_utc"):
        dis[c] = ghana.times(dis[c])
    if dis.empty:
        st.caption("None at the configured thresholds.")
    else:
        st.dataframe(dis[["prediction_id", "game_id", "comparison", "bookmaker", "model_probability",
                          "no_vig_probability", "prob_diff_pp", "disagreement_class", "decimal_odds",
                          "odds_captured_at_utc", "prediction_created_at_utc", "model_version"]],
                     hide_index=True, width="stretch", alt="Model-market disagreements",
                     column_config={"model_probability": st.column_config.NumberColumn("Model P(home)", format="%.3f"),
                                    "no_vig_probability": st.column_config.NumberColumn("No-vig P(home)", format="%.3f"),
                                    "prob_diff_pp": st.column_config.NumberColumn("Diff (pp)", format="%+.1f"),
                                    "odds_captured_at_utc": "Odds captured (Ghana)",
                                    "prediction_created_at_utc": "Predicted (Ghana)"})

st.subheader("Today's mapped games", divider="gray")
day = st.date_input("US date", value=date.today(), key="mi_date", width=200)
st.caption(f"Games from {ghana.hours(day)}.")
fx = D.fixtures_between(D.db_key(), str(day), str(day))
q = load_quotes()
if fx.empty:
    st.caption("No fixtures stored for this date.")
else:
    import pandas as pd
    rows = []
    for f in fx.itertuples():
        g = q[(q["effective_game_id"] == f.game_id) & (q["pre_tipoff"] == 1)]
        rows.append({"game": N.home_first(f"{f.away_team} @ {f.home_team}"), "tipoff": kickoff_gh(f.tipoff_utc),
                     "status": f.status,
                     "bookmakers_with_prices": g["bookmaker"].nunique(),
                     "pregame_snapshots": g["sid"].nunique(),
                     "latest_capture": ghana.times([g["captured_at_utc"].max()])[0]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", alt="Today's games with odds",
                 column_config={"tipoff": "Tip-off (Ghana)", "latest_capture": "Latest capture (Ghana)"})
