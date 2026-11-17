import pandas as pd
import streamlit as st

from nba_edge.db import read_sql
from nba_edge.markets.ingest import confirm_mapping, open_issues
from nba_edge.config import view_only

st.caption("Provider events that could not be matched to exactly one NBA fixture with the same home and away teams. "
           "Their odds are stored but not attached to any game until a mapping is confirmed here. Home and away are "
           "never swapped: an event listed the other way round cannot be mapped.")

iss = open_issues()
resolved = read_sql("SELECT * FROM market_mapping_issues WHERE resolved_at_utc IS NOT NULL ORDER BY resolved_at_utc DESC")
with st.container(horizontal=True):
    st.metric("Open issues", len(iss), border=True)
    st.metric("Events affected", iss["external_event_id"].nunique() if len(iss) else 0, border=True)
    st.metric("Resolved", len(resolved), border=True)

if iss.empty:
    st.success("No unmatched or ambiguous events.", icon=":material/check_circle:")
else:
    st.dataframe(iss[["issue_id", "provider", "external_event_id", "away_team", "home_team", "commence_time_utc",
                      "issue_type", "issue_details", "created_at_utc"]], hide_index=True, width="stretch",
                 alt="Open mapping issues", column_config={"commence_time_utc": "Commence (UTC)",
                                                           "created_at_utc": "Recorded (UTC)"})
    mappable = iss[~iss["issue_type"].isin(["invalid_odds"])].drop_duplicates(["provider", "external_event_id"])
    if len(mappable):
        st.subheader("Confirm a mapping", divider="orange")
        ev_labels = {f"{r.provider}|{r.external_event_id}": f"{r.provider} · {r.external_event_id} · "
                     f"{r.away_team} @ {r.home_team} · {r.commence_time_utc or 'no time'}" for r in mappable.itertuples()}
        key = st.selectbox("Provider event", list(ev_labels), format_func=ev_labels.get, key="mr_event")
        provider, ext = key.split("|", 1)
        fx = read_sql("SELECT game_id, game_date, tipoff_utc, home_team, away_team, status FROM fixtures "
                      "ORDER BY tipoff_utc DESC LIMIT 400")
        fx_labels = {r.game_id: f"{r.game_date} · {r.away_team} @ {r.home_team} · {r.game_id} ({r.status})"
                     for r in fx.itertuples()}
        with st.form("mr_form"):
            gid = st.selectbox("NBA fixture", list(fx_labels), format_func=fx_labels.get, key="mr_fixture")
            f = fx.set_index("game_id").loc[gid]
            c1, c2, c3 = st.columns(3)
            home = c1.text_input("Confirm home team (tricode)", key="mr_home", placeholder=f["home_team"])
            away = c2.text_input("Confirm away team (tricode)", key="mr_away", placeholder=f["away_team"])
            gdate = c3.text_input("Confirm game date (YYYY-MM-DD, US ET)", key="mr_date", placeholder=f["game_date"])
            note = st.text_input("Note / evidence", key="mr_note")
            if st.form_submit_button("Confirm mapping", icon=":material/link:", key="btn_confirm_mapping", disabled=view_only()):
                try:
                    confirm_mapping(provider, ext, gid, home.strip().upper(), away.strip().upper(), gdate.strip(),
                                    note or None)
                    st.success(f"Mapped {ext} to {gid}. Recorded with a UTC timestamp.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

if len(resolved):
    st.subheader("Resolved", divider="gray")
    st.dataframe(resolved[["issue_id", "provider", "external_event_id", "issue_type", "resolution", "resolved_game_id",
                           "resolved_at_utc"]], hide_index=True, width="stretch", alt="Resolved issues")
maps = read_sql("SELECT * FROM market_event_mappings ORDER BY confirmed_at_utc DESC")
if len(maps):
    st.subheader("Confirmed manual mappings", divider="gray")
    st.dataframe(maps, hide_index=True, width="stretch", alt="Manual mappings")
