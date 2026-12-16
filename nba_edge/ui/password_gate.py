"""Single-password gate for a publicly shared deployment.

Active only when ``NBA_EDGE_APP_PASSWORD`` is set (Streamlit secret or environment variable); local runs
without it are unchanged. The password is compared in constant time, failed attempts are slowed down, and
nothing else (no data, no navigation) renders until the session has passed the gate. A successful login
lasts for the browser session (closing the tab or the app restarting asks again).

Two experiences (``nba_edge.access``): this password opens the personal workspace; an optional second secret,
``NBA_EDGE_PRO_PASSWORD``, opens NBA EDGE Pro. The gate records which role the session signed in with.
"""

from __future__ import annotations

import os
import time

import streamlit as st

SECRET = "NBA_EDGE_APP_PASSWORD"
_OK, _FAILS = "_gate_ok", "_gate_fails"


def configured_password() -> str | None:
    try:
        value = st.secrets.get(SECRET)
    except Exception:  # no secrets file (local run)
        value = None
    value = value or os.environ.get(SECRET)
    return str(value) if value else None


def _check() -> None:
    from nba_edge import access
    entered = st.session_state.get("_gate_input", "")
    role = access.ADAPTER.role_for_secret(entered)    # constant-time comparison against each password
    if role is not None:
        st.session_state[_OK] = True
        st.session_state[_FAILS] = 0
        access.set_role(role)
    else:
        st.session_state[_FAILS] = st.session_state.get(_FAILS, 0) + 1
        time.sleep(min(2 ** st.session_state[_FAILS], 30))  # slow down guessing
    st.session_state["_gate_input"] = ""


def require_password() -> None:
    """Stop the script unless no password is configured or this session already entered it."""
    from nba_edge import access
    if not access.ADAPTER.gate_active():
        return
    if st.session_state.get(_OK) and st.session_state.get(access.ROLE_KEY) in access.ROLES:
        return
    st.session_state[_OK] = False      # signed in before roles existed: sign in again to get a role
    from nba_edge.ui import theme
    st.html(theme.CSS)                 # same look on the sign-in screen
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.title(":material/sports_basketball: NBA EDGE AI")
        with st.form("password_gate", border=True):
            st.text_input("Password", type="password", key="_gate_input")
            st.form_submit_button("Enter", type="primary", on_click=_check, width="stretch")
        if st.session_state.get(_FAILS):
            st.error("Incorrect password.", icon=":material/lock:")
    st.stop()
