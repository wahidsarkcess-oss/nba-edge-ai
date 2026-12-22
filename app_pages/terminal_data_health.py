"""Prediction Terminal - Data Health: each data source's status and last successful update, failed feeds, missing
information for upcoming games, stale fixtures and settlement status. Stored records only."""

import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import ghana
from nba_edge.ui import terminal_view as V

db = V.key()
fresh = V.freshness(db)
h = V.data_health(db)
stale_src = fresh[fresh["state"] != "fresh"] if len(fresh) else fresh
settle = h["settlement"]

with st.container(horizontal=True):
    V.metric("Sources up to date", f"{int((fresh['state'] == 'fresh').sum())} of {len(fresh)}" if len(fresh) else "–")
    V.metric("Failed feed runs (7 days)", f"{len(h['failed']):,}")
    V.metric("Stale fixtures", f"{len(h['stale']):,}", help="Started more than 6 hours ago, no final result stored.")
    V.metric("Games missing information", f"{len(h['missing']):,}", help="Next 36 hours.")
    V.metric("Overdue settlements", f"{int(settle['overdue'].sum()) if len(settle) else 0:,}")
    V.metric("Open alerts", f"{len(h['alerts']):,}")

tab_src, tab_fail, tab_miss, tab_stale, tab_settle, tab_alert = st.tabs(
    ["Sources", "Failed feeds", "Missing information", "Stale fixtures", "Settlement", "Alerts"],
    key="term_data_health_tab", on_change="rerun")

if tab_src.open:   # lazy tab: only the open tab loads its data
    with tab_src:
        if fresh.empty:
            V.empty("No data source has reported yet.")
        else:
            st.dataframe(pd.DataFrame({
                "Source": fresh["source"], "State": fresh["state"], "Reported status": fresh["status_reported"],
                "Last successful update (Ghana)": ghana.times(fresh["last_success_utc"]),
                "Age (hours)": fresh["age_hours"], "Expected within (hours)": fresh["limit_hours"],
                "Last failure (Ghana)": ghana.times(fresh["last_failure_utc"])}),
                hide_index=True, width="stretch")
        if len(stale_src):
            st.caption("Stale: " + ", ".join(stale_src["source"]) + ".")

if tab_fail.open:   # lazy tab: only the open tab loads its data
    with tab_fail:
        f = h["failed"]
        if f.empty:
            st.success("No feed run failed in the last 7 days.", icon=":material/check_circle:")
        else:
            st.dataframe(pd.DataFrame({"When (Ghana)": ghana.times(f["at_utc"]), "Feed": f["feed"],
                                       "Step": f["operation"], "Status": f["status"], "Error": f["error"]}),
                         hide_index=True, width="stretch")

if tab_miss.open:   # lazy tab: only the open tab loads its data
    with tab_miss:
        m = N.rows(h["missing"])
        if m.empty:
            st.success("Every game in the next 36 hours has its prediction, lineup and price stored.",
                       icon=":material/check_circle:")
        else:
            st.dataframe(pd.DataFrame({"Start (Ghana)": m["start_utc"].map(kickoff_gh), "Sport": m["sport"],
                                       "Competition": m["competition"], "Match": m["match"], "Missing": m["missing"]}),
                         hide_index=True, width="stretch")

if tab_stale.open:   # lazy tab: only the open tab loads its data
    with tab_stale:
        s = N.rows(h["stale"])
        if s.empty:
            st.success("Every game that started more than 6 hours ago has a final result.", icon=":material/check_circle:")
        else:
            st.dataframe(pd.DataFrame({"Start (Ghana)": s["tipoff_utc"].map(kickoff_gh), "Sport": s["sport"],
                                       "Competition": s["competition"], "Match": s["match"], "Status": s["status"],
                                       "Hours since start": s["hours_since_start"]}), hide_index=True, width="stretch")

if tab_settle.open:   # lazy tab: only the open tab loads its data
    with tab_settle:
        if settle.empty or not int(settle["predictions"].sum()):
            V.empty("No predictions are stored yet.")
        else:
            st.dataframe(settle, hide_index=True, width="stretch", column_config={
                "sport": "Sport", "predictions": "Games predicted", "settled": "Settled",
                "waiting": "Waiting for the game", "overdue": "Overdue (started 6+ hours ago)"})

if tab_alert.open:   # lazy tab: only the open tab loads its data
    with tab_alert:
        a = h["alerts"]
        if a.empty:
            st.success("No open data alerts.", icon=":material/check_circle:")
        else:
            st.dataframe(pd.DataFrame({"Severity": a["severity"], "Type": a["category"], "Message": a["message"],
                                       "First seen (Ghana)": ghana.times(a["first_seen_utc"]),
                                       "Last seen (Ghana)": ghana.times(a["last_seen_utc"])}),
                         hide_index=True, width="stretch")
