import altair as alt
import pandas as pd
import streamlit as st

from nba_edge.ui import data as D
from nba_edge.ui import palette as P

DB = D.db_key()
FP = D.fingerprint(DB)
tg = D.team_games(DB)
if tg.empty:
    st.info("Import games in the Data Center first.", icon=":material/database:")
    st.stop()

teams = D.teams(DB)
labels = {int(t): f"{r.team_abbreviation} · {r.team_name}" for t, r in teams.iterrows()}
with st.container(horizontal=True, vertical_alignment="bottom"):
    team = st.selectbox("Team", list(labels), format_func=labels.get, key="ta_team", width=300)
    season = st.selectbox("Season", D.seasons(DB), key="ta_season", width=160)

m = D.matchups(DB, FP)
home = m[(m["home_team_id"] == team) & (m["season"] == season)]
away = m[(m["away_team_id"] == team) & (m["season"] == season)]


def side(df, pre):
    other = "away" if pre == "home" else "home"
    return pd.DataFrame({
        "game_date": df["game_date"], "opponent": df[f"{other}_team"], "venue": pre,
        "pts": df[f"{pre}_pts"], "opp_pts": df[f"{other}_pts"],
        "elo_pre": df[f"{pre}_elo_pre"], "net_rtg_l10": df[f"{pre}_net_rtg_l10"],
        "off_rtg_l10": df[f"{pre}_off_rtg_l10"], "def_rtg_l10": df[f"{pre}_def_rtg_l10"],
        "rest_days": df[f"{pre}_rest_days"], "games_last_7d": df[f"{pre}_games_last_7d"],
    })


games = pd.concat([side(home, "home"), side(away, "away")]).sort_values("game_date")
games = games.dropna(subset=["pts"])
if games.empty:
    st.info("No completed games for this team and season.")
    st.stop()
games["margin"] = games["pts"] - games["opp_pts"]
games["win"] = games["margin"] > 0

with st.container(horizontal=True):
    st.metric("Record", f"{int(games['win'].sum())}-{int((~games['win']).sum())}", border=True)
    hw = games[games["venue"] == "home"]
    aw = games[games["venue"] == "away"]
    st.metric("Home", f"{int(hw['win'].sum())}-{int((~hw['win']).sum())}", border=True)
    st.metric("Away", f"{int(aw['win'].sum())}-{int((~aw['win']).sum())}", border=True)
    st.metric("Avg margin", f"{games['margin'].mean():+.1f}", border=True)
    st.metric("Latest Elo (pre-game)", f"{games['elo_pre'].iloc[-1]:.0f}", border=True)
    st.metric("Back-to-backs", int((games["rest_days"] == 1).sum()), border=True)

c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        st.markdown("**Elo rating before each game**")
        st.line_chart(games.set_index(pd.to_datetime(games["game_date"]))[["elo_pre"]], height=260,
                      alt="Elo history")
with c2:
    with st.container(border=True):
        st.markdown("**Offensive vs defensive rating** (previous 10 games)")
        st.line_chart(games.set_index(pd.to_datetime(games["game_date"]))[["off_rtg_l10", "def_rtg_l10"]]
                      .rename(columns={"off_rtg_l10": "ORtg", "def_rtg_l10": "DRtg"}), height=260,
                      alt="Rolling offensive and defensive rating")

with st.container(border=True):
    st.markdown("**Game margins** (green = win, red = loss)")
    st.altair_chart(alt.Chart(games.assign(game_date=pd.to_datetime(games["game_date"]))).mark_bar().encode(
        x=alt.X("game_date:T", title=None), y=alt.Y("margin:Q", title="Margin"),
        color=alt.condition("datum.margin > 0", alt.value(P.GREEN), alt.value(P.RED)),
        tooltip=["game_date:T", "opponent", "venue", "pts", "opp_pts"]), height=240, alt="Game margins")

pfp = D.player_fingerprint(DB)
if pfp[0]:
    from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
    st.subheader("Lineup availability", divider="orange")
    st.caption("Pre-game expected Game Score of rostered players who did not play (see Player Intelligence for the "
               "method). Large values mark games with important absences.")

    @st.cache_data(show_spinner="Computing lineup history…", max_entries=8)
    def _lineups(db, fp, team_id, season):
        t = D.team_games(db)
        t = t[(t["team_id"] == team_id) & (t["season"] == season)]
        pg = load_player_rows(None)
        return compute_lineup_table(t, pg[(pg["season"] == season)])

    lt = _lineups(DB, pfp, int(team), season)
    if not lt.empty:
        lt = lt.merge(tg[["game_id", "team_id", "game_date", "wl"]], on=["game_id", "team_id"])
        st.altair_chart(alt.Chart(lt.assign(game_date=pd.to_datetime(lt["game_date"]))).mark_bar(color=P.GOLD).encode(
            x=alt.X("game_date:T", title=None), y=alt.Y("lineup_missing_value:Q", title="Missing expected value"),
            tooltip=["game_date:T", "wl", alt.Tooltip("lineup_missing_value:Q", format=".1f"),
                     alt.Tooltip("lineup_missing_minutes:Q", format=".0f")]), height=220, alt="Missing value by game")

st.subheader("Game list", divider="gray")
st.dataframe(games.sort_values("game_date", ascending=False), hide_index=True, width="stretch", height=320,
             alt="Team games")
