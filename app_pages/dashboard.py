import pandas as pd
import streamlit as st

from nba_edge.analytics import home_win_rate, league_monthly_trend, season_standings
from nba_edge.ui import data as D

DB = D.db_key()
s = D.summary(DB)

if s["team_rows"] == 0:
    st.info(
        "Import historical games in the Data Center to populate the dashboard. "
        "You can upload team game-log CSVs or download a season directly from NBA Stats.",
        title="No data yet", icon=":material/database:",
    )
    st.page_link("app_pages/data_center.py", label="Open Data Center", icon=":material/arrow_forward:")
    st.stop()

from nba_edge.ui import daily_panel, slip, spotlight  # noqa: E402
from nba_edge.ui import terminal_view as V  # noqa: E402

top_pick = spotlight.render()
daily_panel.render()
st.subheader("League overview", divider="gray")

with st.container(horizontal=True):
    st.metric("Games", f"{s['games']:,}", border=True, icon=":material/sports_basketball:")
    st.metric("Seasons", s["seasons"], border=True, icon=":material/calendar_month:")
    st.metric("Teams", s["teams"], border=True, icon=":material/groups:")
    st.metric("Coverage", f"{s['first_date']} → {s['last_date']}", border=True, icon=":material/date_range:")

from datetime import date as _date  # noqa: E402

from nba_edge.ml import registry as _registry  # noqa: E402

_today = str(_date.today())
_fx = D.fixtures_between(DB, _today, _today)
_dep, _kind = _registry.deployment_version()
with st.container(horizontal=True):
    st.metric("Games today", len(_fx), border=True, icon=":material/event:",
              help="From the stored NBA schedule; refresh it on Daily Games.")
    st.metric("Live model", _dep or "none", border=True, icon=":material/model_training:",
              help=f"{_kind} model used for predictions" if _kind else "Train a model in the Model Training Center.")
    try:
        from nba_edge.tracker import load_predictions as _lp
        _p = _lp()
        st.metric("Tracked predictions", f"{len(_p):,}", border=True, icon=":material/fact_check:",
                  help=f"{int(_p['settled_at'].notna().sum()) if len(_p) else 0} settled")
    except Exception:  # pragma: no cover - tracker table always exists after init_db
        pass
from nba_edge.daily import results_staleness as _rs  # noqa: E402

for _w in _rs()["warnings"]:
    st.warning(_w, icon=":material/update:")
if len(_fx):
    st.page_link("app_pages/daily_games.py", label="Open today's games", icon=":material/arrow_forward:")

tg = D.team_games(DB)
feats = D.features(DB)
seasons = D.seasons(DB)

with st.container(horizontal=True, vertical_alignment="bottom"):
    season = st.selectbox("Season", seasons, key="dash_season", width=200)

standings = season_standings(tg, season)
hwr = home_win_rate(tg, season)
season_games = tg[tg["season"] == season]

with st.container(horizontal=True):
    st.metric("Games this season", f"{season_games['game_id'].nunique():,}", border=True)
    st.metric("League avg points", f"{season_games['pts'].mean():.1f}", border=True)
    st.metric("League avg pace", f"{standings['pace'].mean():.1f}" if standings["pace"].notna().any() else "—",
              border=True, help="Possessions per team per game (FGA + 0.44·FTA − OREB + TOV).")
    st.metric("Home win rate", f"{hwr:.1%}" if hwr is not None else "—", border=True)

st.subheader("Standings", divider="orange")
st.dataframe(
    standings, hide_index=True, width="stretch", height=min(38 + 35 * len(standings), 600),
    alt=f"Standings for {season}",
    column_config={
        "rank": st.column_config.NumberColumn("#", width="small"),
        "team": "Team", "team_name": "Name", "gp": "GP", "w": "W", "l": "L",
        "win_pct": st.column_config.ProgressColumn("Win %", min_value=0.0, max_value=1.0, format="percent"),
        "ppg": st.column_config.NumberColumn("PPG", format="%.1f"),
        "opp_ppg": st.column_config.NumberColumn("Opp PPG", format="%.1f"),
        "point_diff": st.column_config.NumberColumn("Diff", format="%+.1f"),
        "off_rtg": st.column_config.NumberColumn("ORtg", format="%.1f"),
        "def_rtg": st.column_config.NumberColumn("DRtg", format="%.1f"),
        "net_rtg": st.column_config.NumberColumn("Net", format="%+.1f"),
        "pace": st.column_config.NumberColumn("Pace", format="%.1f"),
        "home": "Home", "away": "Away",
    },
)

st.subheader("Team form", divider="orange")
teams = standings["team"].tolist()
team = st.selectbox("Team", teams, key="dash_team", width=200)
tf = (feats[(feats["season"] == season) & (feats["team_abbreviation"] == team)].sort_values("game_date")
      if not feats.empty else feats)

if tf.empty:
    st.caption("No feature rows for this team yet — rebuild features in the Data Center.")
else:
    last = tf.iloc[-1]
    with st.container(horizontal=True):
        rec = standings.set_index("team").loc[team]
        st.metric("Record", f"{rec['w']}-{rec['l']}", border=True)
        st.metric("Last-10 point diff (pre last game)",
                  f"{last['pre_l10_point_diff']:+.1f}" if pd.notna(last["pre_l10_point_diff"]) else "—",
                  border=True)
        st.metric("Season net rating", f"{rec['net_rtg']:+.1f}", border=True)
        st.metric("Back-to-backs played", int((tf["pre_back_to_back"] == 1).sum()), border=True)

    c1, c2 = st.columns(2, gap="medium")
    chart = tf.assign(game_date=pd.to_datetime(tf["game_date"]))
    with c1:
        with st.container(border=True):
            st.markdown("**Point differential** — each game vs. trailing 10-game average")
            st.line_chart(
                chart.set_index("game_date")[["point_diff", "pre_l10_point_diff"]]
                .rename(columns={"point_diff": "Game", "pre_l10_point_diff": "Prior 10-game avg"}),
                height=280, alt=f"{team} point differential by game",
            )
    with c2:
        with st.container(border=True):
            st.markdown("**Offensive vs defensive rating** — trailing 10 games")
            st.line_chart(
                chart.set_index("game_date")[["pre_l10_off_rtg", "pre_l10_def_rtg"]]
                .rename(columns={"pre_l10_off_rtg": "ORtg", "pre_l10_def_rtg": "DRtg"}),
                height=280, alt=f"{team} rolling offensive and defensive rating",
            )

st.subheader("League trends", divider="orange")
trend = league_monthly_trend(tg, season)
c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        st.markdown("**Average points per team-game by month**")
        st.bar_chart(trend.set_index("month")[["avg_points"]].rename(columns={"avg_points": "Points"}),
                     height=260, alt="League average points by month")
with c2:
    with st.container(border=True):
        st.markdown("**Net rating by team**")
        st.bar_chart(standings.set_index("team")[["net_rtg"]].rename(columns={"net_rtg": "Net rating"}),
                     height=260, sort="-Net rating", alt="Net rating by team")

slip.add_buttons(top_pick, lambda: V.acc_pool(DB, V.POOL_DAYS))
