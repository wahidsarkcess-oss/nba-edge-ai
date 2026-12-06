"""Streamlit Community Cloud mode: keep the app's local database/models in step with the data-store release.

Activated when ``NBA_EDGE_STORAGE_REPO`` is set (Streamlit secrets: top-level keys are copied into the
environment here). The app reads a local copy that is refreshed at most every ``NBA_EDGE_CLOUD_REFRESH_MINUTES``
(default 10) and only when the release assets changed. The scheduled pipeline is the only writer: anything
changed from the app (predictions, imports, training) stays in this local copy and is replaced on the next refresh.
"""

from __future__ import annotations

import os
import threading
import time

import streamlit as st

from nba_edge.cloud import storage

SECRET_KEYS = ("NBA_EDGE_STORAGE_REPO", "NBA_EDGE_STORAGE_TOKEN", "NBA_EDGE_STORAGE_TAG",
               "NBA_EDGE_CLOUD_REFRESH_MINUTES", "NBA_EDGE_STORAGE_WRITE_TOKEN")


def _load_secrets() -> None:
    try:
        secrets = dict(st.secrets)
    except Exception:  # no secrets file (local run)
        return
    for k in SECRET_KEYS:
        if k in secrets and not os.environ.get(k):
            os.environ[k] = str(secrets[k])


def enabled() -> bool:
    _load_secrets()
    return storage.configured()


def _refresh_minutes() -> int:
    return int(os.environ.get("NBA_EDGE_CLOUD_REFRESH_MINUTES", "10"))


@st.cache_resource(show_spinner=False)
def _sync_state() -> dict:
    return {"last_check": 0.0, "result": None, "error": None, "lock": threading.Lock()}


def sync() -> dict:
    """Pull changed bundles if the refresh interval has passed. Shared by all sessions of this app process."""
    os.environ.setdefault("NBA_EDGE_DATA_SOURCE", "cdn")  # stats.nba.com blocks cloud hosts
    state = _sync_state()
    due = time.time() - state["last_check"] >= _refresh_minutes() * 60
    if (due or state["result"] is None) and state["lock"].acquire(blocking=state["result"] is None):
        try:
            with st.spinner("Loading the latest data..."):
                try:
                    res = storage.pull(("db", "models", "market_models", "logs"), required=("db",),
                                       only_if_changed=True)
                    if any(v not in ("unchanged", "missing") for v in res.values()):
                        st.cache_data.clear()  # pages cache query results; drop them when the data changed
                    state["result"] = {**(state["result"] or {}), **{k: v for k, v in res.items() if v != "unchanged"}}
                    state["error"] = None
                except Exception as exc:  # keep serving the previous copy
                    state["error"] = f"{type(exc).__name__}: {exc}"
                    state["result"] = state["result"] or {}
                state["last_check"] = time.time()
        finally:
            state["lock"].release()
    return state


def sidebar_alert(state: dict) -> None:
    """The sidebar stays navigation only: a one-line warning when the cloud refresh failed (details on the
    System Status page), nothing otherwise."""
    if state.get("error"):
        with st.sidebar:
            st.warning("Cloud data refresh failed - showing the last loaded copy. Details: System Status.",
                       icon=":material/cloud_off:")


def status_panel() -> None:
    """Cloud data details for the System Status page (formerly in the sidebar)."""
    import datetime as _dt
    if not enabled():
        st.caption(":material/computer: Local run - the app reads and writes its own database directly.")
        return
    state = _sync_state()
    res = state.get("result") or {}
    checked = (_dt.datetime.fromtimestamp(state["last_check"], _dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
               if state.get("last_check") else "not yet")
    if state.get("error"):
        st.warning(f"Cloud data refresh failed - showing the last loaded copy. {state['error']}",
                   icon=":material/cloud_off:")
    db = res.get("db", "")
    rows = [("Data source", "Cloud data store (written by the scheduled pipeline)"),
            ("Collected", "Automatically every 30 min (2 h overnight)"),
            ("Reloaded here", f"Every {_refresh_minutes()} min, only when the data changed"),
            ("Last check", checked),
            ("Last download", db if db and db != "unchanged" else "unchanged since the app started")]
    st.dataframe([{"Item": k, "Value": v} for k, v in rows], hide_index=True, width="stretch")
    st.caption("Changes made in this app (predictions, imports, training, manual statuses) are not saved: the "
               "next refresh replaces them with the pipeline's copy.")
