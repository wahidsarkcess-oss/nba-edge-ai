"""System Status (personal only; file kept as workspace.py so its URL is unchanged): app and cloud data status,
system health and private research notes. Read-only for every prediction,
settlement and model record; notes are the owner's own text stored outside the database."""

import json

import pandas as pd
import streamlit as st

from nba_edge import __version__, access
from nba_edge import experiments as EX
from nba_edge import research_notes as RN
from nba_edge.active_models import champion_banner
from nba_edge.db import read_sql
from nba_edge.ui import intel as U

access.require("system_health")
access.require("research_notes")

t_health, t_notes, t_exp = st.tabs([":material/monitor_heart: System status", ":material/edit_note: Research notes",
                                    ":material/science: Experiment log"])


@st.cache_data(ttl=120, show_spinner=False)
def _health(db: str) -> dict:
    def one(sql):
        r = read_sql(sql)
        return r.iloc[0, 0] if len(r) else None
    runs = read_sql("""SELECT run_id, job, trigger, started_at_utc, completed_at_utc, status FROM pipeline_runs
                       ORDER BY run_id DESC LIMIT 15""")
    settle = read_sql("""SELECT run_id, started_at_utc, status, duration_ms, details_json FROM pipeline_operations
                         WHERE operation='settle' ORDER BY op_id DESC LIMIT 1""")
    return {
        "runs": runs, "settle": settle.iloc[0].to_dict() if len(settle) else None,
        "counts": {"Predictions": one("SELECT COUNT(*) FROM predictions"),
                   "Market predictions": one("SELECT COUNT(*) FROM market_predictions"),
                   "Settlements": one("SELECT COUNT(*) FROM market_settlements")},
        "fresh": {"Latest prediction": one("SELECT MAX(created_at) FROM predictions"),
                  "Latest settlement": one("SELECT MAX(settled_at) FROM market_settlements"),
                  "Latest price captured": one("SELECT MAX(captured_at_utc) FROM market_quotes"),
                  "Latest fixture update": one("SELECT MAX(updated_at) FROM fixtures"),
                  "Latest pipeline run": one("SELECT MAX(started_at_utc) FROM pipeline_runs")},
    }


with t_health:
    import importlib

    from nba_edge.cloud import app_sync
    if not hasattr(app_sync, "status_panel"):   # Cloud process kept the pre-update module
        app_sync = importlib.reload(app_sync)
    st.markdown("**Application**")
    st.caption(f"NBA EDGE AI v{__version__} · personal workspace")
    app_sync.status_panel()
    st.page_link("app_pages/data_collection.py", label="Data collection status",
                 icon=":material/fact_check:")
    h = _health(U.db_key())
    st.caption(f"Active models: **{champion_banner(U.champions(), short=False)}**")
    with st.container(horizontal=True):
        for k, v in h["counts"].items():
            st.metric(k, "–" if v is None else f"{int(v):,}", border=True)
    st.markdown("**Data freshness (UTC)**")
    st.dataframe(pd.DataFrame([{"Source": k, "Latest": v or "none"} for k, v in h["fresh"].items()]),
                 hide_index=True, width="stretch")
    st.markdown("**Latest settlement**")
    s = h["settle"]
    if s is None:
        st.caption("No settlement step has run on this database.")
    else:
        m = (json.loads(s["details_json"] or "{}")).get("markets", {})
        ig = m.get("integrity", {})
        st.caption(f"Run {s['run_id']} at {s['started_at_utc']} · {s['status']} · {s['duration_ms']} ms · written "
                   f"{m.get('written', '–')} · already settled {m.get('already_settled', '–')} · pending "
                   f"{m.get('pending', '–')} {m.get('pending_by_reason', '')}")
        flags = {k: v for k, v in ig.items() if isinstance(v, list) and v} | (
            {"duplicates": ig["duplicates"]} if ig.get("duplicates") else {})
        if m.get("error"):
            st.error(f"Market settlement error: {m['error']}", icon=":material/error:")
        elif flags:
            st.warning(f"Integrity flags: {flags}", icon=":material/rule:")
        else:
            st.success("Integrity: no duplicates, corrections, rescheduled games or tracker disagreements.",
                       icon=":material/check_circle:")
    st.markdown("**Recent pipeline runs**")
    if h["runs"].empty:
        st.caption("No pipeline runs recorded.")
    else:
        st.dataframe(h["runs"], hide_index=True, width="stretch")

with t_notes:
    st.caption("Private to the personal workspace; never shown in NBA EDGE Pro. Notes are stored "
               + ("on the private data store." if RN._cloud() else "in data/research_notes.json on this machine."))
    if not RN.can_save():
        st.info("Saving notes needs the NBA_EDGE_STORAGE_WRITE_TOKEN secret.", icon=":material/lock:")
    with st.form("rn_add", clear_on_submit=True, border=True):
        title = st.text_input("Title", max_chars=120)
        body = st.text_area("Note", max_chars=RN.MAX_LEN, height=140)
        with st.container(horizontal=True):
            tags = st.text_input("Tags (comma separated)", width=300)
            market = st.selectbox("Market", [None, "moneyline", "spread", "total"], width=200,
                                  format_func=lambda m: "Any" if m is None else U.market_label(m))
        if st.form_submit_button("Save note", type="primary", icon=":material/save:", disabled=not RN.can_save()):
            try:
                RN.add(title, body, tags, market)
            except Exception as exc:  # noqa: BLE001 - show the reason, keep the page usable
                st.error(f"Could not save: {exc}", icon=":material/error:")
            else:
                st.success("Saved.", icon=":material/check_circle:")
    try:
        notes = RN.load()
    except Exception as exc:  # noqa: BLE001 - storage unreachable
        notes = []
        st.info(f"Notes are not available here ({type(exc).__name__}).", icon=":material/info:")
    if not notes:
        st.caption("No notes yet.")
    for n in notes:
        with st.expander(f"{n['title']} · {n['created_at'][:10]}" + (f" · {U.market_label(n['market'])}"
                                                                      if n.get("market") else "")):
            st.markdown(n["body"])
            if n.get("tags"):
                st.caption(" · ".join(f"#{t}" for t in n["tags"]))
            if RN.can_save() and st.button("Delete", key=f"rn_del_{n['id']}", icon=":material/delete:"):
                RN.delete(n["id"])
                st.rerun()

VERDICT_LABEL = {"better": "Challenger better", "worse": "Challenger worse",
                 "no_clear_difference": "No clear difference", "too_few_games": "Too few games to judge"}

with t_exp:
    st.caption("Every model idea is tested as an experiment: both models are fitted only on earlier games and scored "
               "on the same unseen games. 'Challenger better' means the 95% interval of the score difference "
               "is entirely below zero: Brier score for yes/no chances, average miss (MAE) for points. Recording only: no experiment changes the live models.")
    log = EX.load()
    if log.empty:
        st.caption("No experiments yet.")
    else:
        view = log.assign(verdict=log["verdict"].map(VERDICT_LABEL).fillna(log["status"]))[
            ["experiment_id", "sport", "market", "hypothesis", "baseline", "challenger", "n_test", "metric", "baseline_score",
             "challenger_score", "score_diff", "verdict", "data_start", "data_end", "code_version"]]
        st.dataframe(view, hide_index=True, width="stretch",
                     column_config={"experiment_id": "ID", "n_test": "Test games",
                                    "metric": "Score",
                                    "baseline_score": st.column_config.NumberColumn("Baseline", format="%.4f"),
                                    "challenger_score": st.column_config.NumberColumn("Challenger", format="%.4f"),
                                    "score_diff": st.column_config.NumberColumn("Difference", format="%+.4f")})
