"""Daily Intelligence Status panel (rendered at the top of the Overview page).

Buttons call the real orchestrator jobs. Duplicate execution is prevented by the pipeline lock (any
running job disables the buttons, and a second job is refused by the lock itself).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nba_edge import collection
from nba_edge import daily_orchestrator as orch
from nba_edge.db import read_sql
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui.data import db_key

ACTIONS = {
    "prepare": ("Prepare today's data", ":material/download:", lambda: orch.prepare("ui")),
    "odds": ("Refresh odds", ":material/sync:", lambda: orch.monitor("ui", force=True)),
    "predict": ("Generate predictions", ":material/online_prediction:", lambda: orch.predict("ui")),
    "run": ("Run daily pipeline", ":material/play_circle:", lambda: orch.run_daily("ui")),
    "results": ("Update results", ":material/scoreboard:", lambda: orch.postgame("ui")),
    "monitoring": ("Refresh monitoring", ":material/monitoring:", lambda: orch.refresh_monitoring("ui")),
}


def _active_lock() -> dict | None:
    lk = read_sql("SELECT * FROM pipeline_locks")
    if lk.empty:
        return None
    r = lk.iloc[0]
    return r.to_dict() if pd.Timestamp(r["expires_at_utc"]) > pd.Timestamp.now(tz="UTC") else None


def _run(key: str) -> None:
    label, _, fn = ACTIONS[key]
    try:
        res = fn()
        st.session_state.daily_feedback = (res["status"], label, orch.format_result(res))
    except orch.JobLocked as exc:
        st.session_state.daily_feedback = ("locked", label, str(exc))
    except Exception as exc:  # surfaced to the user, never hidden
        st.session_state.daily_feedback = ("failed", label, f"{type(exc).__name__}: {exc}")
    st.cache_data.clear()


@st.cache_data(ttl=300, show_spinner="Checking today's data coverage...")
def _coverage(db: str) -> dict:
    """Coverage replays every saved prediction against its stored prices, which took tens of seconds on every
    click of the page. Kept five minutes; each button above clears it after its job runs."""
    return collection.coverage()


def render() -> None:
    st.subheader("Daily Intelligence Status", divider="orange")
    st.session_state.setdefault("daily_feedback", None)
    today = orch.eastern_today()
    c = _coverage(db_key())
    health = collection.source_health().set_index("source")
    fx = read_sql("SELECT status FROM fixtures WHERE game_date=?", (today,))
    last_pred = read_sql("SELECT completed_at_utc, status FROM pipeline_operations WHERE operation='predict' "
                         "ORDER BY op_id DESC LIMIT 1")

    def hstat(src):
        return health.loc[src, "status"] if src in health.index else "—"
    with st.container(horizontal=True):
        st.metric(f"Games today (US date {today})", len(fx), border=True)
        st.metric("Odds feed", hstat("odds"), border=True)
        st.metric("Fixture feed", hstat("fixtures"), border=True)
        st.metric("Last prediction run (Ghana)",
                  kickoff_gh(last_pred["completed_at_utc"].iloc[0]) if len(last_pred) else "never",
                  border=True, help=last_pred["status"].iloc[0] if len(last_pred) else None)
    with st.container(horizontal=True):
        st.metric("Predictions saved", c["predictions"], border=True)
        st.metric("Decision-time odds coverage",
                  f"{c['pct_decision_odds']:.0f}%" if c["pct_decision_odds"] is not None else "—", border=True)
        st.metric("Closing odds coverage",
                  f"{c['pct_closing_odds']:.0f}%" if c["pct_closing_odds"] is not None else "—", border=True)
        st.metric("Awaiting results", c["awaiting_results"], border=True)
        st.metric("Settled", c["settled"], border=True, help=f"{c['eligible_for_settlement']} eligible now")

    lock = _active_lock()
    if lock:
        st.info(f"A pipeline job ('{lock['job']}') has been running since {lock['acquired_at_utc']}; controls are "
                "disabled until it finishes.", icon=":material/hourglass_top:")
    with st.container(horizontal=True):
        for key, (label, icon, _) in ACTIONS.items():
            st.button(label, icon=icon, key=f"btn_daily_{key}", on_click=_run, args=(key,), disabled=bool(lock),
                      type="primary" if key == "run" else "secondary")
    st.caption("Order matters: odds are refreshed before predictions are generated, so every new prediction has "
               "decision-time odds. Predictions are only made for fixtures with fresh, complete odds and up-to-date "
               "results; each fixture is predicted once per model version.")
    fb = st.session_state.daily_feedback
    if fb:
        status, label, text = fb
        fn = {"success": st.success, "skipped": st.info, "partial": st.warning}.get(status, st.error)
        fn(f"**{label}: {status.upper()}**", icon=":material/task_alt:" if status == "success" else ":material/info:")
        st.code(text, language=None)
    st.page_link("app_pages/data_collection.py", label="Open Data Collection Monitor", icon=":material/arrow_forward:")
