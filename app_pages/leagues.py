"""Other leagues (college basketball, NHL): daily predictions from the team-rating model (tracking mode)."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.leagues import LEAGUES
from nba_edge.leagues.daily import MODEL_VERSION, load_predictions
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import cards

ET = ZoneInfo("America/New_York")

LEAGUE = st.selectbox("League", list(LEAGUES), key="lg_league", width=320,
                      format_func=lambda k: N.competition(k) + (" (soccer)" if LEAGUES[k].get("three_way") else ""))
st.caption("Predictions from a team-rating model (offense / defense ratings with home advantage, fitted on every "
           "earlier game) using ESPN's scoreboard. **Tracking mode:** each pick is saved with the DraftKings price at "
           "prediction time; no edge over the market is claimed until the live record shows one.")


@st.cache_data(ttl=300, show_spinner=False)
def _load(league: str) -> pd.DataFrame:
    return load_predictions(league)


p = _load(LEAGUE)
if p.empty:
    st.info(f"No {N.competition(LEAGUE)} predictions yet. The pipeline backfills two seasons on its first run, "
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
    day = st.selectbox("US date", days, index=days.index(default), key=f"lg_day_{LEAGUE}", width=180)
    only_odds = st.toggle("Only games with odds", key="lg_odds")
v = p[p["game_date"] == day]
if only_odds:
    v = v[v["ml_home"].notna()]
v = v.sort_values(["tipoff_utc", "prediction_id"])
st.caption(f"{len(v)} game(s) · model {MODEL_VERSION[LEAGUE]} · start times are Ghana time. The dates are US "
           "dates, so a game in the first hours after midnight in Ghana is listed under the day before.")
st.markdown(cards.cards_html(N.rows(v), cards.league_card), unsafe_allow_html=True)   # football names as on SportyBet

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
    table = pd.DataFrame({
        "Game": ou["away_abbr"] + " @ " + ou["home_abbr"], "Start (Ghana)": ou["tipoff_utc"].map(kickoff_gh),
        "Line": ou["total_line"],
        "Model total": ou["pred_total"].round(dec), "Lean": ou["ou_side"].str.title(), "Prob.": ou["ou_prob"],
        "Model - line": ou["ou_edge"], "Final total": ou["ou_actual"], "Result": ou["ou_result"].str.title(),
        "Correct": ou["ou_correct"].map({1.0: "✅", 0.0: "❌"}),
    })
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Line": st.column_config.NumberColumn(format="%g"),
        "Model total": st.column_config.NumberColumn(format=f"%.{dec}f"),
        "Prob.": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "Model - line": st.column_config.NumberColumn(format="%+.1f"),
        "Final total": st.column_config.NumberColumn(format="%.0f")})

# ---------------------------------------------------------------- football: score model markets (research view)
if LEAGUES[LEAGUE].get("three_way"):
    from nba_edge.leagues import dixon_coles as DC  # noqa: E402
    from nba_edge.leagues.store import load_games  # noqa: E402

    @st.cache_data(ttl=1800, show_spinner=False)
    def _score_markets(league: str, day: str) -> pd.DataFrame:
        return DC.predict_day(load_games(league), day)

    st.subheader(":material/scoreboard: More markets from the score model", divider="green")
    st.caption("A Dixon-Coles score model gives a chance for every scoreline, so correct score, both teams to "
               "score, team goals and Asian handicap all come from one consistent picture. Fitted on earlier games "
               "only. On about 14,000 past games it was better than the current model for both teams to score, "
               "about the same for draws and over 2.5, and slightly worse for home wins, so the picks above still "
               "use the current model. Fair odds = 1 / chance: a price below them is not worth taking. "
               "**Tracking only:** nothing here is a bet.")
    sm = _score_markets(LEAGUE, str(day))
    if sm.empty:
        st.info("Not enough earlier games to fit the score model for this date.", icon=":material/info:")
    else:
        names = v.set_index("game_id")[["home_abbr", "away_abbr"]] if {"home_abbr", "away_abbr"} <= set(v.columns) \
            else None
        sm = sm[sm["game_id"].isin(v["game_id"])] if len(v) else sm
        rows = []
        for r in sm.to_dict("records"):
            ah = min(r["asian_handicap"], key=lambda a: abs(a["win"] - a["lose"]))
            gid = r["game_id"]
            game = f"{names.loc[gid, 'away_abbr']} @ {names.loc[gid, 'home_abbr']}" \
                if names is not None and gid in names.index else gid
            rows.append({"Game": game, "Expected goals": f"{r['exp_home_goals']:.1f} - {r['exp_away_goals']:.1f}",
                         "Likely scores": ", ".join(f"{c['score']} ({c['prob']:.0%})" for c in r["correct_score"][:3]),
                         "Both score": r["btts_yes"], "Over 2.5": r["over_2.5"], "Home 2+ goals": r["home_over_1.5"],
                         "Away 2+ goals": r["away_over_1.5"],
                         "Fair Asian line (home)": f"{ah['line']:+g} @ {ah['fair_odds']:.2f}" if ah["fair_odds"] else "-",
                         "Thin data": not (r["home_known"] and r["away_known"])})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Both score": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Over 2.5": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Home 2+ goals": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Away 2+ goals": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
