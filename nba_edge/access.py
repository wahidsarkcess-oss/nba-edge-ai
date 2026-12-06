"""Access control foundation: two experiences (Personal, Pro) on one application and one database.

Roles
  personal  the owner's workspace: every page, model diagnostics, research notes, system health.
  pro       NBA EDGE Pro: Match Centre, the public performance record and selected team insights.

Where the role comes from (``AuthAdapter``)
  ``PasswordAdapter`` (default) reuses the existing password gate (``nba_edge.ui.password_gate``):
    NBA_EDGE_APP_PASSWORD  -> personal   (the existing secret; unchanged behaviour for the owner)
    NBA_EDGE_PRO_PASSWORD  -> pro        (optional; shared by every Pro viewer)
  With no password configured at all (a local run), the session is personal, as before.

Enforcement is server side: ``streamlit_app.py`` registers only the pages a role may open (Streamlit serves
nothing else) AND calls ``require_page`` before running the page, and personal-only pages call
``require(feature)`` themselves. Hiding navigation is never the only protection.

LIMITATION - not production user isolation: Pro is ONE shared password, not individual accounts. There is no
per-user identity, subscription state, revocation of a single viewer or audit trail. A real subscription product
needs an identity provider (e.g. Streamlit's OIDC login) behind a new ``AuthAdapter``; the page and feature
rules below stay the same.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import streamlit as st

PERSONAL, PRO = "personal", "pro"
ROLES = (PERSONAL, PRO)
PRO_SECRET = "NBA_EDGE_PRO_PASSWORD"
ROLE_KEY, PREVIEW_KEY = "_access_role", "_access_preview_pro"

# feature -> roles allowed
FEATURES = {
    "match_centre": {PERSONAL, PRO},
    "performance_record": {PERSONAL, PRO},
    "team_insights": {PERSONAL, PRO},          # selected, descriptive team analytics
    "team_analytics_full": {PERSONAL},          # matchups, situations, every model version
    "model_intelligence": {PERSONAL},
    "research_notes": {PERSONAL},
    "system_health": {PERSONAL},
    "internal_pages": {PERSONAL},               # every pre-existing page (training, data center, markets, ...)
}

# pages Pro may open (url path = file name without .py). Every other page is personal-only.
PRO_PAGES = ("match_centre", "performance_record", "team_intelligence")


class AuthAdapter(Protocol):
    def role_for_secret(self, entered: str) -> str | None: ...
    def gate_active(self) -> bool: ...


def _secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets file (local run)
        value = None
    value = value or os.environ.get(name)
    return str(value) if value and str(value).strip() else None     # empty / blank secret = not configured


class PasswordAdapter:
    """Role from which configured password was entered (compared in constant time)."""

    def passwords(self) -> dict[str, str]:
        from nba_edge.ui.password_gate import SECRET
        out = {PERSONAL: _secret(SECRET), PRO: _secret(PRO_SECRET)}
        return {k: v for k, v in out.items() if v}

    def gate_active(self) -> bool:
        return bool(self.passwords())

    def role_for_secret(self, entered: str) -> str | None:
        """The role whose password was entered. If both secrets are the same value (a misconfiguration), the
        password only ever opens Pro - least privilege - so a Pro viewer can never reach the personal workspace."""
        import hmac
        hits = set()
        for role, expected in self.passwords().items():   # check every password: no early exit timing
            if hmac.compare_digest(entered.encode("utf-8"), expected.encode("utf-8")):
                hits.add(role)
        return PRO if PRO in hits else (PERSONAL if hits else None)


ADAPTER: AuthAdapter = PasswordAdapter()


def set_role(role: str) -> None:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    st.session_state[ROLE_KEY] = role


def signed_in_role() -> str:
    """The role the session signed in with (personal when no gate is configured)."""
    if not ADAPTER.gate_active():
        return PERSONAL
    role = st.session_state.get(ROLE_KEY)
    return role if role in ROLES else PRO             # unknown state never grants personal


def current_role() -> str:
    """Effective role: a personal session can preview the Pro experience (never the other way round)."""
    role = signed_in_role()
    if role == PERSONAL and st.session_state.get(PREVIEW_KEY):
        return PRO
    return role


def allowed(feature: str, role: str | None = None) -> bool:
    return (role or current_role()) in FEATURES[feature]


def page_allowed(url_path: str, role: str | None = None) -> bool:
    role = role or current_role()
    return role == PERSONAL or url_path in PRO_PAGES


def require(feature: str) -> None:
    """Stop the page (server side) unless the session's role has ``feature``."""
    if not allowed(feature):
        st.error("This section is part of the personal workspace.", icon=":material/lock:")
        st.stop()


def tag_page(page, path: str):
    """Record the page's script name on the page object (``streamlit_app.P`` does this for every page)."""
    page.edge_key = Path(path).stem
    return page


def page_key(page) -> str:
    """Page identity from its script file ('app_pages/match_centre.py' -> 'match_centre'), set by ``tag_page``.
    Not the URL: a role's default page always has the URL path ''. An untagged page has no key (never allowed
    for Pro)."""
    return getattr(page, "edge_key", "") or ""


def require_page(page) -> None:
    if not page_allowed(page_key(page)):
        st.error("This page is not available in NBA EDGE Pro.", icon=":material/lock:")
        st.stop()
