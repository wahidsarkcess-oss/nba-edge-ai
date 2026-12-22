"""Team Intelligence: descriptive team-level analysis of settled predictions.

Pro sees the selected insights (team table for the active model, one team's home/away record). The personal
workspace adds schedule and opponent-strength splits, matchups, game situations and every model version.
Descriptive only: differences between groups are not evidence of a cause."""

import streamlit as st

from nba_edge import access
from nba_edge import intelligence as I
from nba_edge import sportybet_names as N
from nba_edge.ui import intel as U

access.require("team_insights")
full = access.allowed("team_analytics_full")

st.caption("How the predictions have fared in games involving each team. Every figure shows its sample size; teams "
           f"with fewer than {I.MIN_TEAM_SAMPLE} settled games are listed but not ranked. Splits use only information "
           "available before tip-off (schedule, pre-game Elo, projected total) unless labelled otherwise. "
           "Descriptive only - a difference between groups does not show a cause.")

rec, ctx = U.load()
if rec.empty:
    U.no_data("No settled outcomes yet.")
    st.stop()

with st.container(horizontal=True, vertical_alignment="bottom"):
    market = st.segmented_control("Market", I.MARKETS, default="moneyline", format_func=U.market_label,
                                  key="ti_market") or "moneyline"
with st.container(horizontal=True, vertical_alignment="bottom"):
    mv = U.version_picker(rec, market, f"ti_v_{market}", allow_history=full)

trows = I.team_rows(rec, ctx, market, mv) if mv else rec.iloc[0:0]
if trows.empty:
    U.no_data()
    st.stop()

err_help = {"spread": "MAE / bias of the predicted margin from this team's side (positive bias = the model rated the "
                      "team too high).",
            "total": "MAE / bias of the predicted game total in this team's games (positive = over-projected).",
            "moneyline": "Accuracy of the predicted winner in this team's games."}[market]

st.markdown(f"**Teams · {U.market_label(market)} · {mv}**")
tt = I.team_table(trows, market)
tt["team"] = tt["team"].map(lambda t: f"{N.nba(t)} ({t})")
cols = ["rank", "team", "n", "graded", "accuracy"] + (["error_n", "mae", "bias"] if market != "moneyline" else []) + \
    ["sample_ok"]
U.table(tt[cols])
ranked = int(tt["rank"].notna().sum())
st.caption(f"{err_help} {ranked} of {len(tt)} teams have enough games to be ranked"
           + (" (by MAE, lower first)." if market != "moneyline" else " (by accuracy)."))

teams = sorted(trows["team"].unique())
team = st.selectbox("Team", teams, format_func=lambda t: f"{N.nba(t)} ({t})", key="ti_team")
sp = I.team_splits(trows, team, market)
if not full:
    sp = sp[sp["split"] == "Venue"]
st.markdown(f"**{N.nba(team)} · splits**")
U.table(sp if market != "moneyline" else sp.drop(columns=["error_n", "mae", "bias"], errors="ignore"))

if full:
    st.divider()
    t_sit, t_match = st.tabs(["Game situations", "Matchups"])
    with t_sit:
        by = st.segmented_control(
            "Split by", ["pick", "rest", "strength", "projected", "final"], default="rest", key="ti_by",
            format_func={"pick": "Side picked", "rest": "Back-to-back", "strength": "Pre-game Elo",
                         "projected": "Projected total", "final": "Final total"}.get) or "rest"
        s = I.situations(rec, ctx, market, mv, by)
        U.table(s if market != "moneyline" else s.drop(columns=["error_n", "mae", "bias"], errors="ignore"))
        notes = {"rest": "Back-to-back from the published schedule (a team's previous game on the day before); "
                         "'Unknown' when the previous game is not in the data.",
                 "strength": "Bands of the home team's pre-game Elo win probability stored with the prediction.",
                 "projected": "Bands of the projected total stored with the prediction (known before tip-off).",
                 "final": "Bands of the FINAL total - known only after the game. Shows where errors occurred; it is "
                          "not a pre-game signal.",
                 "pick": "The side the model picked; 'no line' rows have no decision-time line (not graded)."}
        st.caption(notes[by] + " Each game counted once.")
    with t_match:
        mm = I.matchups(trows, market, min_n=2)
        if mm.empty:
            st.caption("No pairing has two or more settled games yet.")
        else:
            mm["matchup"] = mm["matchup"].map(lambda pair: " vs ".join(map(N.nba, pair.split(" vs "))))
            U.table(mm if market != "moneyline" else mm.drop(columns=["error_n", "mae", "bias"], errors="ignore"))
            st.caption("Pairings with at least 2 settled games, each game once. Small samples: descriptive only.")
