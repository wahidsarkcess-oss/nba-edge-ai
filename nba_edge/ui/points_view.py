"""Points projections view (Player Intelligence page): team points and player points for coming NBA games."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nba_edge import points as P
from nba_edge import sportybet_names as N
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.players import projections as PR
from nba_edge.ui import data as D


@st.cache_data(ttl=900, show_spinner="Projecting team points...")
def _teams(db: str, days: int) -> pd.DataFrame:
    return P.upcoming(days=days)


@st.cache_data(ttl=900, show_spinner="Projecting player points...")
def _players(db: str, days: int) -> pd.DataFrame:
    return PR.upcoming(days=days)


def _games(df: pd.DataFrame) -> pd.Series:
    return (df["away_team"] + " @ " + df["home_team"]).map(N.home_first)


def _record() -> None:
    from nba_edge import experiments as E
    log = E.load()
    if log.empty:
        return
    mine = log[(log["sport"] == "NBA") & log["challenger"].isin([P.CHALLENGER, PR.CHALLENGER])
               & (log["status"] == "done")].drop_duplicates("market")
    if mine.empty:
        st.caption("The research log has no test of these projections yet; it runs with the daily pipeline.")
        return
    lines = []
    for r in mine.itertuples():
        lines.append(f"{r.market}: average miss {r.challenger_score:.1f} points against {r.baseline_score:.1f} for "
                     f"{r.baseline} ({r.verdict.replace('_', ' ')}, {int(r.n_test):,} unseen games)")
    st.caption("**Tested on unseen games:** " + "; ".join(lines) + ".")


def points_view() -> None:
    st.caption("Expected points for the coming NBA games, from free box-score data only. Team points come from "
               "attack and defence ratings with recent games weighted more; player points are scoring rate x "
               "expected minutes x how much the opponent has allowed lately. **Informational only - not betting "
               "advice; no bookmaker prices are used.**")
    days = st.segmented_control("Games in the next", [1, 2, 3], default=2, key="pts_days",
                                format_func=lambda d: f"{d} day{'s' if d > 1 else ''}")
    db = D.db_key()
    t = _teams(db, days or 2)
    if t.empty:
        st.info("No scheduled NBA games in this window, or too few finished games to rate the teams.",
                icon=":material/event_busy:")
        return
    _record()
    line = st.number_input("Check a total line (optional)", min_value=0.0, max_value=400.0, value=None, step=0.5,
                           key="pts_line", placeholder="for example 224.5", width=240)
    view = pd.DataFrame({
        "Tip-off (Ghana)": t["t"].map(kickoff_gh), "Game": _games(t),
        "Home points": t["home_pts"], "Away points": t["away_pts"], "Total": t["total"],
        "Total range (80%)": [f"{a - 1.28 * s:.0f}-{a + 1.28 * s:.0f}" for a, s in zip(t["total"], t["sd_total"])]})
    if line:
        view[f"Over {line:g}"] = [P.p_over(a, line, s) for a, s in zip(t["total"], t["sd_total"])]
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "Home points": st.column_config.NumberColumn(format="%.1f"),
        "Away points": st.column_config.NumberColumn(format="%.1f"),
        "Total": st.column_config.NumberColumn(format="%.1f"),
        **({f"Over {line:g}": st.column_config.NumberColumn(format="percent")} if line else {})})

    st.markdown("**Player points**")
    p = _players(db, days or 2)
    if p.empty:
        st.caption("No player projections yet: players need 5 games this season and about 10 expected minutes.")
        return
    p = p.assign(game=_games(p))
    pick = st.selectbox("Game", ["All games", *p["game"].unique()], key="pts_game", width=420)
    if pick != "All games":
        p = p[p["game"] == pick]
    st.dataframe(pd.DataFrame({
        "Game": p["game"],
        "Team": [N.nba(h if home == 1 else a) for h, a, home in zip(p["home_team"], p["away_team"], p["home"])],
        "Player": p["player_name"], "Projected points": p["projection"], "Season average": p["season_avg"],
        "Expected minutes": p["exp_min"], "Opponent factor": p["opp_factor"],
        "Injury report": p["status"].replace("", "-")}), hide_index=True, width="stretch", column_config={
        "Projected points": st.column_config.NumberColumn(format="%.1f"),
        "Season average": st.column_config.NumberColumn(format="%.1f"),
        "Expected minutes": st.column_config.NumberColumn(format="%.0f"),
        "Opponent factor": st.column_config.NumberColumn(format="%.2f",
                                                         help="Above 1: this opponent has allowed more points lately "
                                                              "than the league average.")})
    st.caption("Players listed out or doubtful on the latest official injury report are left out. Their minutes are "
               "not yet given to teammates, so a team missing a key player may be projected a little low.")
