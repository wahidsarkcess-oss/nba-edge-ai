"""Single-password gate for a publicly shared deployment.

Active only when ``NBA_EDGE_APP_PASSWORD`` is set (Streamlit secret or environment variable); local runs
without it are unchanged. The password is compared in constant time, failed attempts are slowed down, and
nothing else (no data, no navigation) renders until the session has passed the gate. A successful login
lasts for the browser session (closing the tab or the app restarting asks again).

What was typed is taken out of the session before it is compared, and compared once, however often "Enter" was
tapped. After a wrong password the session has to wait (2, 4, 8, 16, then 30 seconds); what is sent before that is
not compared. A new session starts without a wait, so what stops guessing is the length of the password.

Two experiences (``nba_edge.access``): this password opens the personal workspace; an optional second secret,
``NBA_EDGE_PRO_PASSWORD``, opens NBA EDGE Pro. The gate records which role the session signed in with, and which page
the address named, so that a link (a phone message's) opens its page after signing in instead of the start page:
``streamlit_app.py`` goes there only if that role's menu has the page.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from urllib.parse import urlsplit

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

SECRET = "NBA_EDGE_APP_PASSWORD"
_OK, _BOX = "_gate_ok", "_gate_box"
LINK = "_gate_link"     # the page named in the address when the app was opened; "" for the start page
# the names of the app's two password fields begin like this: the one here, and the one in app_pages/booking_codes.py
FIELDS = ("_gate_input", "_booking_typed")
WRONG = "Incorrect password."
EARLY = "Too soon after a wrong password, so this one was not checked."
EMPTY = "Type the password first."
_TURN = threading.Lock()


def configured_password() -> str | None:
    try:
        value = st.secrets.get(SECRET)
    except Exception:  # no secrets file (local run)
        value = None
    value = value or os.environ.get(SECRET)
    return str(value) if value else None


def _field(box: dict) -> str:
    """The name of the password field. Every password that is sent gives the next field another one: it is new and empty."""
    return f"{FIELDS[0]}_{box['sent']}"


def _wait(box: dict) -> int:
    """How many seconds this session still has to wait before its next try."""
    return max(0, math.ceil(box["until"] - time.monotonic()))


def _check(field: str, box: dict) -> None:
    """"Enter" was tapped. Streamlit calls this before it runs any part of the app, and has put what was typed in the
    session's data by then. So the text is taken out of there first, and compared after that.

    A second tap starts a second run at once, and Streamlit ends the first one at its next use of st.session_state. So
    there is none after the first line: the answer goes in ``box``, one object of the session that is changed in place."""
    entered = st.session_state.pop(field, None)
    box["came"] = bool(entered)
    from nba_edge import access
    with _TURN:                             # a second tap waits here for the answer to the first, which is its answer too
        if field != _field(box):
            return
        if not entered:                     # not a try, so not a wrong one either: often a second tap on "Enter"
            box["say"] = box["say"] or EMPTY
            return
        box["sent"] += 1
        if _wait(box):
            box["say"] = EARLY
            return
        role = access.ADAPTER.role_for_secret(entered)    # constant-time comparison against each password
        if role is None:
            box["wrong"] += 1
            box["until"] = time.monotonic() + min(2 ** box["wrong"], 30)    # slow down guessing
            box["say"] = WRONG
        else:
            box["role"] = role


def _drop_copies() -> None:
    """Delete whatever Streamlit still has of a password field for this session.

    A password that was sent has been checked and is gone when a run begins (_check here, _try on the Booking Codes page).
    A text that is there now is a copy: the browser sends it once more if something else is tapped, or the connection is
    lost, before the answer is on the screen; after a restart of the app that goes to a new session. st.session_state
    doesn't show such a copy, and Streamlit drops it only when a run is complete: not after st.stop(), with which the
    closed app and many of its pages end. So this looks where Streamlit keeps the fields: what came just now, and before."""
    try:
        state = get_script_run_ctx().session_state._state
        for values in (state._new_widget_state.states, state._old_state):
            for name in list(values):
                if any(field in name for field in FIELDS):
                    values.pop(name, None)
    except Exception as exc:  # noqa: BLE001 - the app opens also with a Streamlit that keeps them elsewhere; the tests notice
        logging.getLogger(__name__).warning("Copies of a typed password could not be deleted: %s", type(exc).__name__)


def _linked_page() -> str:
    """"goals_screener" for the address "https://.../goals_screener"."""
    try:
        return urlsplit(st.context.url or "").path.rstrip("/").rpartition("/")[2]
    except Exception:  # noqa: BLE001 - signing in must never fail because of the address
        return ""


def require_password() -> None:
    """Stop the script unless no password is configured or this session already entered it."""
    from nba_edge import access
    _drop_copies()
    if not access.ADAPTER.gate_active():
        return
    if st.session_state.get(_OK) and st.session_state.get(access.ROLE_KEY) in access.ROLES:
        return
    # what the box remembers: how many passwords were sent, and wrong; until when to wait; what to say; the role that one
    # opened; and whether one came with this very run. Never the password.
    box = st.session_state.setdefault(_BOX, {"sent": 0, "wrong": 0, "until": 0.0, "say": "", "role": None, "came": False})
    if role := box["role"]:
        access.set_role(role)
        st.session_state[_OK] = True
        box.update(role=None, wrong=0, say="")
    if role or box["came"]:            # Streamlit keeps the browser's message, with the text, until its run is over
        box["came"] = False
        st.rerun()                     # so that is now, and the next run shows the answer
    st.session_state[_OK] = False      # signed in before roles existed: sign in again to get a role
    if LINK not in st.session_state:
        st.session_state[LINK] = _linked_page()
    from nba_edge.ui import theme
    st.html(theme.CSS)                 # same look on the sign-in screen
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.title(":material/sports_basketball: NBA EDGE AI")
        with st.form(f"password_gate_{box['sent']}", border=True, clear_on_submit=True):    # empties the browser's field
            st.text_input("Password", type="password", key=_field(box))
            st.form_submit_button("Enter", type="primary", on_click=_check, args=(_field(box), box), width="stretch")
        if box["say"]:
            st.error(box["say"], icon=":material/lock:")
        if left := _wait(box):
            st.write(f"Wait {left} second{'s' if left > 1 else ''} before the next try.")
    st.stop()
