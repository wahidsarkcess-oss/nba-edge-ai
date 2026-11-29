"""Other leagues (college basketball, NHL): daily predictions from the team-rating model (tracking mode)."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from nba_edge.leagues import LEAGUES
from nba_edge.leagues.daily import MODEL_VERSION, load_predictions
from nba_edge.ui import cards

ET = ZoneInfo("America/New_York")

LEAGUE = st.segmented_control("League", list(LEAGUES), default="ncaab", key="lg_league",
                              format_func=lambda k: LEAGUES[k]["label"]) or "ncaab"
st.caption("Predictions from a team-rating model (offense / defense ratings with home advantage, fitted on every "
           "earlier game) using ESPN's scoreboard. **Tracking mode:** each pick is saved with the DraftKings price at "
           "prediction time; no edge over the market is claimed until the live record shows one.")


@st.cache_data(ttl=300, show_spinner=False)
def _load(league: str) -> pd.DataFrame:
    return load_predictions(league)


p = _load(LEAGUE)
if p.empty:
    st.info(f"No {LEAGUES[LEAGUE]['label']} predictions yet. The pipeline backfills two seasons on its first run, "
            "then predicts every game in the next 36 hours.", icon=":material/info:")
    st.stop()

settled = p[p["correct"].notna()]
with st.container(horizontal=True):
    st.metric("Predictions", f"{len(p):,}", border=True)
    st.metric("Settled", f"{len(settled):,}", border=True)
    st.metric("Record", f"{int(settled['correct'].sum())}-{int(len(settled) - settled['correct'].sum())}"
              if len(settled) else "-", border=True)
    st.metric("Accuracy", f"{settled['correct'].mean():.1%}" if len(settled) else "-", border=True)

if len(settled):
    conf = settled["home_win_prob"].where(settled["home_win_prob"] >= 0.5, 1 - settled["home_win_prob"])
    by = (settled.assign(conf=conf, bucket=pd.cut(conf, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]))
          .groupby("bucket", observed=True).agg(games=("correct", "size"), stated=("conf", "mean"),
                                                actual=("correct", "mean")).reset_index())
    with st.expander("Record by confidence", icon=":material/insights:"):
        st.dataframe(by, hide_index=True, column_config={
            "bucket": "Model confidence", "stated": st.column_config.NumberColumn("Stated", format="percent"),
            "actual": st.column_config.NumberColumn("Actual", format="percent")})

today = datetime.now(UTC).astimezone(ET).date()
days = sorted(p["game_date"].unique(), reverse=True)
default = str(today) if str(today) in days else days[0]
with st.container(horizontal=True, vertical_alignment="bottom"):
    day = st.selectbox("Date (ET)", days, index=days.index(default), key=f"lg_day_{LEAGUE}", width=180)
    only_odds = st.toggle("Only games with odds", key="lg_odds")
v = p[p["game_date"] == day]
if only_odds:
    v = v[v["ml_home"].notna()]
v = v.sort_values(["tipoff_utc", "prediction_id"])
st.caption(f"{len(v)} game(s) · model {MODEL_VERSION[LEAGUE]}")
st.markdown(cards.cards_html(v, cards.league_card), unsafe_allow_html=True)
