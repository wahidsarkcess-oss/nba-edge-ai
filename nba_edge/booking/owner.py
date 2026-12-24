"""Who may create booking codes: one Google account, the owner's.

This is separate from the Personal / Pro passwords (``nba_edge.access``), which stay as they are and open the rest of
the app. Creating codes spends the owner's credits, so a shared password is not enough: the owner signs in with Google
through Streamlit's OIDC login, and the server compares the verified email address with ``BOOKING_OWNER_EMAIL``.

``check()`` reads only what the server holds: the app's secrets and ``st.user`` (the identity Streamlit read from
Google's signed token and keeps in a cookie signed with ``cookie_secret``). Nothing the browser can type or change
decides. Everything fails closed: a missing or doubtful setting, another identity provider, an unverified address or
another account all mean "no". Messages name settings, never their values.
"""

from __future__ import annotations

import hmac
import importlib.util
import re
from collections.abc import Mapping
from dataclasses import dataclass

import streamlit as st

OWNER_SECRET = "BOOKING_OWNER_EMAIL"
GOOGLE_METADATA = "https://accounts.google.com/.well-known/openid-configuration"
GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")       # Google's own two spellings
CALLBACK = "/oauth2callback"
MIN_COOKIE_SECRET = 32            # the cookie secret signs the identity: a short one could be guessed
_AUTH_KEYS = ("redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url")
_EMAIL = re.compile(r"[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]+")

OK, NOT_CONFIGURED, SIGNED_OUT, UNVERIFIED, NOT_OWNER = "ok", "not_configured", "signed_out", "unverified", "not_owner"
MESSAGES = {
    OK: "Signed in as the owner.",
    SIGNED_OUT: "Only the owner can create booking codes. Sign in with the owner's Google account.",
    UNVERIFIED: "Google has not verified this account's email address, so it can't be used here.",
    NOT_OWNER: "This Google account is not the owner's, so it can't create booking codes.",
}


class NotOwner(PermissionError):
    """The person using this session is not the verified owner."""


@dataclass(frozen=True)
class Access:
    state: str
    message: str
    email: str | None = None      # only ever the owner's own address, once verified

    @property
    def ok(self) -> bool:
        return self.state == OK


def secret(name: str) -> str | None:
    """A text setting from Streamlit Secrets; None when it is missing, blank or not a text."""
    try:
        value = st.secrets.get(name)
    except Exception:  # noqa: BLE001 - no secrets file, or one that can't be read: not configured
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _auth_section() -> Mapping:
    try:
        section = st.secrets.get("auth")
    except Exception:  # noqa: BLE001 - as above
        return {}
    return section if isinstance(section, Mapping) else {}


def _setup_problem() -> str | None:
    """What is missing or wrong in the app's settings, or None. Never contains a value."""
    owner = secret(OWNER_SECRET)
    if not owner:
        return f"{OWNER_SECRET} is not set."
    if not _EMAIL.fullmatch(owner):
        return f"{OWNER_SECRET} must be exactly one email address."
    auth = _auth_section()
    missing = [k for k in _AUTH_KEYS if not str(auth.get(k) or "").strip()]
    if missing:
        return f"Google sign-in is not set up: [auth] needs {', '.join(missing)}."
    if str(auth["server_metadata_url"]).strip() != GOOGLE_METADATA:
        return "Google sign-in is not set up: server_metadata_url in [auth] is not Google's."
    if not str(auth["redirect_uri"]).strip().endswith(CALLBACK):
        return f"Google sign-in is not set up: redirect_uri in [auth] must end with {CALLBACK}."
    if len(str(auth["cookie_secret"]).strip()) < MIN_COOKIE_SECRET:
        return f"cookie_secret in [auth] must be a random text of at least {MIN_COOKIE_SECRET} characters."
    if importlib.util.find_spec("authlib") is None:
        return "The Authlib package that Google sign-in needs is not installed."
    return None


def _claims() -> dict:
    """The signed-in identity; empty when nobody is signed in or Streamlit has no sign-in."""
    try:
        return dict(st.user.to_dict())
    except Exception:  # noqa: BLE001 - no identity means no access
        return {}


def _same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.strip().casefold().encode("utf-8"), b.strip().casefold().encode("utf-8"))


def check() -> Access:
    """Whether this session belongs to the verified owner. Call it again before every step that matters."""
    if problem := _setup_problem():
        return Access(NOT_CONFIGURED, f"Booking codes are switched off. {problem}")
    who = _claims()
    if who.get("is_logged_in") is not True:
        return Access(SIGNED_OUT, MESSAGES[SIGNED_OUT])
    # an identity from another provider, or one issued for another app, is nobody here
    if who.get("iss") not in GOOGLE_ISSUERS or who.get("aud") != str(_auth_section()["client_id"]).strip():
        return Access(NOT_OWNER, MESSAGES[NOT_OWNER])
    email = who.get("email")
    if who.get("email_verified") is not True or not isinstance(email, str) or not email.strip():
        return Access(UNVERIFIED, MESSAGES[UNVERIFIED])
    if not _same(email, secret(OWNER_SECRET) or ""):
        return Access(NOT_OWNER, MESSAGES[NOT_OWNER])
    return Access(OK, MESSAGES[OK], email.strip())


def require() -> None:
    """Raise ``NotOwner`` unless ``check()`` says yes."""
    if not (access := check()).ok:
        raise NotOwner(access.message)
