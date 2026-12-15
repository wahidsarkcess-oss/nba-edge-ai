from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from nba_edge.fixtures import current_season_label
from nba_edge.players.availability import STATUSES, fetch_espn_injuries, record_status, status_history
from nba_edge.players.ingest import fetch_player_season, player_coverage
from nba_edge.players.stats import player_game_log, recent_form, season_summary
from nba_edge.ui import data as D

DB = D.db_key()
PFP = D.player_fingerprint(DB)
st.session_state.setdefault("pl_msg", None)


def _download():
    season = st.session_state.pl_dl_season
    try:
        _, rep = fetch_player_season(season)
        st.session_state.pl_msg = ("success", f"{season}: {rep.message} ({rep.duplicates:,} already stored, "
                                              f"{rep.invalid} invalid).")
    except RuntimeError as exc:
        st.session_state.pl_msg = ("error", str(exc))
    D.clear_caches()


def _espn():
    try:
        r = fetch_espn_injuries()
        msg = f"ESPN injury feed: {r['matched']} statuses recorded"
        if r["unmatched"]:
            msg += f"; {len(r['unmatched'])} unmatched (recorded without a player link): " + ", ".join(r["unmatched"][:8])
        st.session_state.pl_msg = ("success", msg + ".")
    except RuntimeError as exc:
        st.session_state.pl_msg = ("error", f"{exc} Enter statuses manually below.")
    D.clear_caches()


with st.container(horizontal=True, vertical_alignment="bottom"):
    seasons_all = D.seasons(DB) or [current_season_label()]
    st.selectbox("Download player game logs for season", seasons_all, key="pl_dl_season", width=220)
    st.button("Download from NBA Stats", icon=":material/cloud_download:", on_click=_download, key="btn_pl_download")
    st.button("Pull ESPN injury report", icon=":material/healing:", on_click=_espn, key="btn_espn")
if st.session_state.pl_msg:
    k, t = st.session_state.pl_msg
    (st.success if k == "success" else st.error)(t)

if PFP[0] == 0:
    st.info("No player box scores stored yet. Download a season above.", title="No player data",
            icon=":material/person_off:")
    st.stop()

with st.expander("Player data coverage by season", icon=":material/fact_check:"):
    st.dataframe(player_coverage(), hide_index=True, width="stretch", alt="Player data coverage")

tab = st.segmented_control("View", ["Player statistics", "Availability", "Points projections"],
                           default="Player statistics", key="pl_view")

teams = D.teams(DB)
labels = {int(t): f"{r.team_abbreviation} · {r.team_name}" for t, r in teams.iterrows()}

if tab == "Player statistics":
    with st.container(horizontal=True, vertical_alignment="bottom"):
        season = st.selectbox("Season", D.player_seasons(DB, PFP), key="pl_season", width=160)
        team = st.selectbox("Team", ["All teams", *labels], format_func=lambda t: labels.get(t, t), key="pl_team",
                            width=280)
        min_gp = st.number_input("Min games", 1, 82, 10, key="pl_mingp", width=120)
    pg = D.player_games(DB, PFP, season)
    if team != "All teams":
        pg = pg[pg["team_id"] == team]
    summ = season_summary(pg)
    summ = summ[summ["gp"] >= min_gp]
    st.subheader("Season averages", divider="orange")
    st.dataframe(summ, hide_index=True, width="stretch", height=380, alt="Player season averages",
                 column_config={"player_id": None,
                                **{c: st.column_config.NumberColumn(format="%.1f") for c in
                                   ("min", "pts", "reb", "ast", "stl", "blk", "tov", "game_score")},
                                "fg_pct": st.column_config.NumberColumn("FG%", format="percent"),
                                "fg3_pct": st.column_config.NumberColumn("3P%", format="percent"),
                                "usg_pct": st.column_config.NumberColumn("USG%", format="%.1f")})
    st.subheader("Recent form (last 5 / 10 games played)", divider="orange")
    rf = recent_form(pg)
    rf = rf[rf["player_id"].isin(summ["player_id"])]
    cols = ["player_name", "team_abbreviation", "last_game", "l5_min", "l5_pts", "l5_reb", "l5_ast", "l5_fg_pct",
            "l5_usg_pct", "l10_min", "l10_pts", "l10_reb", "l10_ast", "l10_stl", "l10_blk", "l10_tov", "l10_fg_pct",
            "l10_fg3_pct", "l10_usg_pct"]
    st.dataframe(rf[cols].sort_values("l10_pts", ascending=False), hide_index=True, width="stretch", height=360,
                 alt="Player recent form",
                 column_config={c: st.column_config.NumberColumn(format="percent" if "pct" in c and "usg" not in c
                                                                 else "%.1f") for c in cols[3:]})
    st.subheader("Player game log", divider="orange")
    opts = summ.set_index("player_id")["player_name"].to_dict()
    if opts:
        pid = st.selectbox("Player", list(opts), format_func=opts.get, key="pl_player", width=320)
        log = player_game_log(pg, pid)
        st.altair_chart(alt.Chart(log.assign(game_date=pd.to_datetime(log["game_date"]))).transform_fold(
            ["pts", "pts_l5", "pts_l10"]).mark_line(point=False).encode(
            x=alt.X("game_date:T", title=None), y=alt.Y("value:Q", title="Points"),
            color=alt.Color("key:N", legend=alt.Legend(orient="bottom", title=None))),
            height=260, alt="Points per game with 5 and 10 game averages")
        st.dataframe(log.sort_values("game_date", ascending=False), hide_index=True, width="stretch", height=280,
                     alt="Game log")

elif tab == "Points projections":
    from nba_edge.ui.points_view import points_view
    points_view()

else:
    st.caption("Statuses are never assumed: players without a recorded status are **unknown**. Every update is "
               "kept in the history with its source and time. Players who drop off the ESPN list become unknown, "
               "not available.")
    from nba_edge.players.availability import injury_freshness
    _fr = injury_freshness()
    (st.warning if _fr["stale"] else st.caption)(_fr["message"])
    with st.container(horizontal=True, vertical_alignment="bottom"):
        team = st.selectbox("Team", list(labels), format_func=labels.get, key="av_team", width=300)
        gdate = st.date_input("For game date", value=date.today(), key="av_date", width=180)
    lu = D.expected_lineup(DB, PFP, int(team), str(gdate))
    from nba_edge.players.availability import current_statuses
    cur = current_statuses(None, as_of=str(gdate))
    st_map = cur.set_index("player_id")[["status", "raw_status", "source", "recorded_at", "reason"]] if not cur.empty \
        else pd.DataFrame(columns=["status", "raw_status", "source", "recorded_at", "reason"])
    if lu.empty:
        st.info("No recent player data for this team.")
    else:
        view = lu.join(st_map, on="player_id")
        view["status"] = view["status"].fillna("unknown")
        st.markdown(f"**Expected rotation** (from the team's last 10 games of {lu['season_of_data'].iloc[0]})")
        st.dataframe(view[["player_name", "expected_minutes", "expected_value", "rotation", "status", "raw_status",
                           "source", "recorded_at", "reason"]], hide_index=True, width="stretch", alt="Expected rotation",
                     column_config={"expected_minutes": st.column_config.NumberColumn("Exp. min", format="%.1f"),
                                    "expected_value": st.column_config.NumberColumn("Exp. game score", format="%.1f"),
                                    "rotation": st.column_config.CheckboxColumn("Rotation")})
        unknown = view[(view["status"] == "unknown") & view["rotation"]]
        if len(unknown):
            st.warning(f"{len(unknown)} rotation player(s) have no confirmed status: "
                       + ", ".join(unknown["player_name"]) + ". Predictions will be flagged as having incomplete "
                       "lineup information.", icon=":material/help:")

        with st.form("status_form", border=True):
            st.markdown("**Manual status update**")
            names = view.set_index("player_id")["player_name"].to_dict()
            c1, c2, c3 = st.columns(3)
            pid = c1.selectbox("Player", list(names), format_func=names.get, key="av_player")
            status = c2.selectbox("Status", STATUSES, key="av_status")
            scope = c3.segmented_control("Applies to", ["This game date", "Until changed"], default="This game date",
                                         key="av_scope")
            reason = st.text_input("Reason / source note", key="av_reason", placeholder="e.g. official injury report")
            if st.form_submit_button("Record status", icon=":material/save:", key="btn_record_status"):
                record_status(names[pid], status, player_id=int(pid), team_id=int(team), reason=reason or None,
                              effective_date=str(gdate) if scope == "This game date" else None, source="manual")
                st.success(f"Recorded {names[pid]}: {status}.")
                D.clear_caches()
                st.rerun()

    st.markdown("**Status history**")
    st.dataframe(status_history(team_id=int(team)), hide_index=True, width="stretch", height=260,
                 alt="Status history")
