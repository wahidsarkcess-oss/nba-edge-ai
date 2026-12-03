"""Other leagues (college basketball, NHL): daily predictions from the team-rating model (tracking mode)."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from nba_edge.leagues import LEAGUES
from nba_edge.leagues.daily import MODEL_VERSION, load_predictions
from nba_edge.ui import cards

ET = ZoneInfo("America/New_York")

LEAGUE = st.selectbox("League", list(LEAGUES), key="lg_league", width=320,
                      format_func=lambda k: LEAGUES[k]["label"] + (" (soccer)" if LEAGUES[k].get("three_way") else ""))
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
from nba_edge.leagues.performance import summary as _perf

perf = _perf(LEAGUE)
with st.container(horizontal=True):
    st.metric("Flat-stake profit", f"{perf['profit']:+.2f}u" if perf["bets"] else "-", border=True,
              help="1 unit on every settled pick that had a moneyline price when it was made.")
    st.metric("ROI", f"{perf['roi_pct']:+.1f}%" if perf["roi_pct"] is not None else "-", border=True)
    st.metric("Beat the close", f"{perf['beat_close_rate']:.0%}" if perf["beat_close_rate"] is not None else "-",
              border=True, help="Share of settled picks whose price at prediction beat the last pregame price.")
    st.metric("Avg CLV", f"{perf['avg_clv_pct']:+.2f}%" if perf["avg_clv_pct"] is not None else "-", border=True,
              help="Mean of price at prediction / closing price - 1.")

if len(settled):
    from nba_edge.leagues.picks import add_pick
    conf = add_pick(settled)["pick_prob"]   # three-way (soccer) picks can be below 50%
    bins = [0.33, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0] if LEAGUES[LEAGUE].get("three_way") else [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    by = (settled.assign(conf=conf, bucket=pd.cut(conf, bins))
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

# ---------------------------------------------------------------- over / under (separate section)
from nba_edge.leagues.totals import add_over_under, summary as _ou_summary  # noqa: E402

st.subheader(":material/swap_vert: Over / Under", divider="orange")
st.caption("The model's projected total against the bookmaker's over/under line at prediction time (ESPN / "
           "DraftKings). Probability from the league model's score distribution (normal for basketball, Poisson "
           "goals for hockey). **Tracking only:** no over/under prices are stored, so no edge is claimed.")
ou_all = _ou_summary(LEAGUE)
with st.container(horizontal=True):
    st.metric("O/U picks", f"{ou_all['picks']:,}", border=True)
    st.metric("O/U record", f"{ou_all['wins']}-{ou_all['losses']}" + (f"-{ou_all['pushes']}" if ou_all["pushes"] else "")
              if ou_all["graded"] else "-", border=True, help="Wins-losses(-pushes) of settled over/under leans.")
    st.metric("O/U hit rate", f"{ou_all['hit_rate']:.1%}" if ou_all["hit_rate"] is not None else "-", border=True,
              help="About 52.4% is needed to break even at typical -110 prices.")
ou = add_over_under(v)
ou = ou[ou["ou_side"].notna()]
if ou.empty:
    st.info("No over/under lines for the games on this date.", icon=":material/info:")
else:
    dec = LEAGUES[LEAGUE].get("decimals", 0)
    tip = pd.to_datetime(ou["tipoff_utc"], utc=True).dt.tz_convert(ET).dt.strftime("%I:%M %p").str.lstrip("0")
    table = pd.DataFrame({
        "Game": ou["away_abbr"] + " @ " + ou["home_abbr"], "Tipoff (ET)": tip, "Line": ou["total_line"],
        "Model total": ou["pred_total"].round(dec), "Lean": ou["ou_side"].str.title(), "Prob.": ou["ou_prob"],
        "Model - line": ou["ou_edge"], "Final total": ou["ou_actual"], "Result": ou["ou_result"].str.title(),
        "Correct": ou["ou_correct"].map({1.0: "✅", 0.0: "❌"}),
    })
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Line": st.column_config.NumberColumn(format="%g"),
        "Model total": st.column_config.NumberColumn(format=f"%.{dec}f"),
        "Prob.": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=1),
        "Model - line": st.column_config.NumberColumn(format="%+.1f"),
        "Final total": st.column_config.NumberColumn(format="%.0f")})
