"""Who may create booking codes: whoever knows the owner's password, and nobody else.

This is separate from the Personal / Pro passwords (``nba_edge.access``), which stay as they are and open the rest of
the app. Creating codes spends the owner's credits, so the page has a password of its own.

The app never holds that password, only an Argon2id hash of it: the Streamlit secret ``BOOKING_OWNER_PASSWORD_HASH``, made
on the owner's own computer with ``scripts/booking_password_hash.py``. ``sign_in()`` lets the argon2 library compare (in
constant time) and keeps nothing of what was typed: it is not stored, logged or repeated in a message. Streamlit itself has the
text before that, in the session's data, as it has the value of every field; the page takes it out of there before it calls
``sign_in()`` (``_try()`` in ``app_pages/booking_codes.py``). What the session gets is a stamp, which is good for this hash in this
running app: a new hash, a restart or an update of the app ends every session, and no other value in its place opens the page.

Everything fails closed: without the secret, with one that is not such a hash, or without the library the answer is "no".
There is no default password and no other way in. Messages name settings, never their values.

Guessing: ``_Door`` counts wrong passwords for all visitors together and makes everybody wait after a few. The count is in
this process's memory, so a restart or an update of the app starts it again. More is not promised.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import math
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import streamlit as st

HASH_SECRET = "BOOKING_OWNER_PASSWORD_HASH"
MAKER = "scripts/booking_password_hash.py"
_HASH = re.compile(r"\$argon2id\$v=19\$m=([1-9][0-9]{4,5}),t=([1-9][0-9]?),p=([1-9][0-9]?)\$[A-Za-z0-9+/]{22}\$[A-Za-z0-9+/]{43}")
# (memory in KiB, rounds, lanes) a hash may ask for: at least OWASP's minimum for Argon2id, at most what a small server can take
WEAKEST, HEAVIEST = (19_456, 2, 1), (262_144, 10, 16)
LONGEST = 1024                    # characters; nobody's password is longer

SESSION = "_booking_owner"        # st.session_state: the stamp of a session that entered the password; empty after a wrong one
_STAMP_KEY = os.urandom(32)       # of this process only

OK, NOT_CONFIGURED, SIGNED_OUT, WRONG, WAIT = "ok", "not_configured", "signed_out", "wrong", "wait"
MESSAGES = {
    OK: "Signed in as the owner.",
    SIGNED_OUT: "Only the owner can create booking codes. Enter the owner's password.",
    WRONG: "That is not the owner's password.",
}


class NotOwner(PermissionError):
    """The person using this session has not entered the owner's password."""


@dataclass(frozen=True)
class Access:
    state: str
    message: str

    @property
    def ok(self) -> bool:
        return self.state == OK


class _Door:
    """Wrong passwords in a row, from all sessions of this process together, and how long everybody has to wait after them.

    ``lock`` lets one password be checked at a time: a check uses 64 MB of memory on purpose, and guesses sent at the same moment
    must not slip past the count."""
    FREE, FIRST, MOST = 5, 60.0, 900.0       # tries without a wait; then seconds, doubled each time up to the most

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.lock, self._clock, self._wrong, self._until = threading.Lock(), clock, 0, 0.0

    def wait(self) -> float:
        """Seconds until the next try; 0 if there is no wait."""
        return max(0.0, self._until - self._clock())

    def count(self, right: bool) -> None:
        self._wrong = 0 if right else self._wrong + 1
        if self._wrong >= self.FREE:
            self._until = self._clock() + min(self.FIRST * 2 ** min(self._wrong - self.FREE, 10), self.MOST)


_DOOR = _Door()
TURN = threading.Lock()           # the page holds it from taking a typed password out of the form until its answer is noted


def secret(name: str) -> str | None:
    """A text setting from Streamlit Secrets; None when it is missing, blank or not a text."""
    try:
        value = st.secrets.get(name)
    except Exception:  # noqa: BLE001 - no secrets file, or one that can't be read: not configured
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _setup_problem(stored: str | None) -> str | None:
    """What is missing or wrong in the app's settings, or None. Never contains a value."""
    if not stored:
        return f'{HASH_SECRET} is not set. In Secrets it must stand above every line that starts with "[".'
    asked = _HASH.fullmatch(stored)
    if not asked or not all(low <= int(x) <= high for low, x, high in zip(WEAKEST, asked.groups(), HEAVIEST, strict=True)):
        return f"{HASH_SECRET} is not a hash the app accepts. Make a new one with {MAKER}, and never put the password itself there."
    if importlib.util.find_spec("argon2") is None:
        return "The argon2-cffi package, which checks the password, is not installed yet. If that stays, reboot the app once."
    return None


def _stamp(stored: str) -> bytes:
    """What a signed-in session holds. Nobody can make one without this process, and it says nothing about the hash."""
    return hmac.new(_STAMP_KEY, stored.encode("utf-8"), hashlib.sha256).digest()


def _closed(problem: str) -> Access:
    return Access(NOT_CONFIGURED, f"Booking codes are switched off. {problem}")


def check() -> Access:
    """Whether this session entered the owner's password. Call it again before every step that matters."""
    stored = secret(HASH_SECRET)
    if problem := _setup_problem(stored):
        return _closed(problem)
    mine = st.session_state.get(SESSION)
    if not isinstance(mine, bytearray) or not hmac.compare_digest(mine, _stamp(stored)):
        return Access(SIGNED_OUT, MESSAGES[SIGNED_OUT])
    return Access(OK, MESSAGES[OK])


def require() -> None:
    """Raise ``NotOwner`` unless ``check()`` says yes."""
    if not (access := check()).ok:
        raise NotOwner(access.message)


def _matches(stored: str, entered: str) -> bool | None:
    """Whether ``entered`` is the password behind the hash; None if that could not be found out."""
    if len(entered) > LONGEST:
        return False
    try:
        from argon2 import PasswordHasher
        from argon2.exceptions import VerifyMismatchError
        try:
            return PasswordHasher().verify(stored, entered) is True
        except VerifyMismatchError:
            return False
    except Exception:  # noqa: BLE001 - whatever went wrong, the door stays closed and nothing of it is shown
        return None


def sign_in(entered: str) -> Access:
    """Open the page for this session if ``entered`` is the owner's password. Asks nobody outside the app.

    Streamlit can end a run at every access to ``st.session_state``, for example for a second tap. So the place for the stamp is
    made before the check and filled in place after it: a password that was compared counts, whatever becomes of the run."""
    stored = secret(HASH_SECRET)
    if problem := _setup_problem(stored):
        return _closed(problem)
    if not entered:
        return Access(SIGNED_OUT, "Type the owner's password first.")
    mine = st.session_state[SESSION] = bytearray()
    with _DOOR.lock:                          # nothing of Streamlit in here: it could end the run between a try and its count
        wait = _DOOR.wait()
        right = None if wait else _matches(stored, entered)
        if right is not None:
            _DOOR.count(right)
    if wait:
        minutes = math.ceil(wait / 60)
        return Access(WAIT, f"Too many wrong passwords. Try again in {minutes} minute{'s' if minutes > 1 else ''}.")
    if right is None:
        return _closed(f"The password can't be checked right now. If that goes on, make a new hash with {MAKER}.")
    if not right:
        return Access(WRONG, MESSAGES[WRONG])
    mine[:] = _stamp(stored)
    return Access(OK, MESSAGES[OK])


def sign_out() -> None:
    """End this session's access. Other tabs and devices keep theirs; a new hash ends them all."""
    st.session_state.pop(SESSION, None)
