"""The legs picked for the next accumulator, shared by every page that shows or changes them.

They are the keys of the shared pool (``accumulator.pool``) in ``st.session_state["acc_legs"]``, which is also the key of
the Accumulator Builder's own list. Nothing here predicts, saves or bets.
"""

from __future__ import annotations

import streamlit as st
from streamlit.errors import StreamlitPageNotFoundError

KEY = "acc_legs"
MAX_LEGS = 20
BUILDER, SPORTYBET = "app_pages/accumulator.py", "app_pages/mixed_slip.py"


def legs() -> list[str]:
    return list(st.session_state.get(KEY) or [])


def toggle(key: str) -> None:
    """Add the leg, or take it out again if it is picked. More than ``MAX_LEGS`` are never added."""
    now = legs()
    if key in now:
        st.session_state[KEY] = [k for k in now if k != key]
    elif len(now) < MAX_LEGS:
        st.session_state[KEY] = [*now, key]


def clear() -> None:
    st.session_state[KEY] = []


def link(path: str, label: str, icon: str) -> None:
    """A link to another page of the app, or nothing if this menu does not have that page."""
    try:
        st.page_link(path, label=label, icon=icon)
    except StreamlitPageNotFoundError:
        pass
