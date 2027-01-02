"""The lasting record of paid requests, so that no booking is charged twice, also after the app restarted.

Where it is: one small file, ``booking-ledger.json``, in a PRIVATE GitHub repository that holds nothing else, with a token
that can only reach that repository. Streamlit Community Cloud does not keep local files ("Community Cloud apps do not
guarantee the persistence of local file storage", docs.streamlit.io), and the app's own data store is public and is
replaced file by file without a check, so neither can be used. This module knows no database and no other file of the app.

How it keeps two requests apart: GitHub replaces a file only for a writer that names the version it has read (the file's
``sha``); any other writer gets a conflict. So every change is "read, check, write if nobody wrote since". Of two processes
that want the same booking exactly one saves its claim; the other reads again and finds it.

The order: ``claim`` is saved, confirmed by the version GitHub returns and read back BEFORE the paid request leaves the app.
A claim is never undone by time. If the app dies at any point after it, the record still says "sending", which counts as an
unknown outcome and blocks that booking until the provider says what happened or the owner clears it.

What a "booking" is: the bookmaker and the picks (``workflow.fingerprint``), not the check or the provider's plan, which are
new every time. Each paid request for it is an ``attempt`` with its own number.

Everything fails closed: a missing setting, a public repository, no answer, a conflict that doesn't end or a file that
can't be read all raise ``LedgerUnavailable``, and then nothing is paid. The record holds the picks as text, odds, times,
the outcome and the provider's numbers for it. It never holds the API key, a token, an email address or anything about bets.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timedelta

import requests

GITHUB = "https://api.github.com"
FILE = "booking-ledger.json"
VERSION, UNFINISHED = 1, 0
TIMEOUT = (10, 20)
TRIES = 5                                # reads and writes of the record only; a paid request is never repeated
# beyond so many requests, or picks in them, older settled ones go: GitHub gives files up to 1 MB back
KEEP, KEEP_PICKS, KEEP_FOR = 300, 6_000, timedelta(days=30)
REPO_SECRET, TOKEN_SECRET = "BOOKING_LEDGER_REPO", "BOOKING_LEDGER_TOKEN"
_REPO = re.compile(r"[A-Za-z0-9-]{1,39}/[A-Za-z0-9._-]{1,100}")

SENDING, CREATED, FAILED, UNKNOWN, CLEARED = "sending", "created", "failed", "unknown", "cleared"
BLOCKING = (SENDING, UNKNOWN)            # somebody may have been charged, and nobody knows
# what a record can still become. Only an answer or the owner ends a block; a code that turns up later always counts
_NEXT = {SENDING: (CREATED, FAILED, UNKNOWN, CLEARED), UNKNOWN: (CREATED, FAILED, UNKNOWN, CLEARED), CLEARED: (CREATED,),
         CREATED: (), FAILED: ()}
NOT_SAVED = "The record could not be saved for certain, so no code was requested."


class LedgerUnavailable(RuntimeError):
    """The record can't be used right now, so nothing may be paid. ``str()`` is safe to show."""


class LedgerMissing(LedgerUnavailable):
    """The repository is there, but the file is not: never made, or gone."""


class AlreadyRequested(ValueError):
    """This booking has a request that the owner's confirmation did not know of."""


class UnresolvedRequest(AlreadyRequested):
    """This booking has a request with an unknown outcome."""


class _Conflict(Exception):
    """Somebody else wrote the file since it was read."""


@dataclass(frozen=True)
class Record:
    """One paid request and what became of it."""
    booking: str
    attempt: int
    bookmaker: str
    picks: tuple[str, ...]                  # as shown to the owner
    odds: str                               # combined odds the owner confirmed
    at: datetime
    nonce: str = ""                         # of the process that claimed it
    status: str = SENDING
    message: str = ""
    code: str = ""
    verified: bool | None = None            # the provider loaded the code back; None: it did not say
    total_odds: str = ""                    # the provider's figure for the finished code
    credits: int | None = None
    request_id: str = ""
    operation_id: str = ""
    warnings: tuple[str, ...] = field(default=())

    @property
    def idempotency_key(self) -> str:
        """The provider's own lock. The same for a request of this booking and attempt from any process, also if this
        record were lost: the provider then answers for the first request instead of charging a second one."""
        return f"nba-edge-{self.booking}-{self.attempt}"


# ---------------------------------------------------------------- the file's text
def _dump(records: list[Record]) -> str:
    rows = [{**asdict(r), "at": r.at.isoformat()} for r in records]
    return json.dumps({"version": VERSION, "records": rows}, indent=1, ensure_ascii=False)


_TYPES = {"attempt": (int,), "credits": (int, type(None)), "verified": (bool, type(None)), "picks": (list,), "warnings": (list,)}


def _record(row) -> Record:
    if not isinstance(row, dict) or set(row) != {f.name for f in fields(Record)}:
        raise ValueError("fields")
    for name, value in row.items():
        if not isinstance(value, _TYPES.get(name, (str,))) or (name in ("attempt", "credits") and isinstance(value, bool)):
            raise ValueError(name)
    at = datetime.fromisoformat(row["at"])
    if at.tzinfo is None or row["status"] not in _NEXT or row["attempt"] < 1 or not row["booking"]:
        raise ValueError("values")
    return Record(**{**row, "at": at, "picks": tuple(map(str, row["picks"])), "warnings": tuple(map(str, row["warnings"]))})


def _load(text: str) -> list[Record]:
    """Every record, or ``LedgerUnavailable``: a file that is only partly readable might hide a block."""
    try:
        data = json.loads(text)
        if data["version"] == UNFINISHED:
            raise LedgerUnavailable(f"Making the booking record was not finished. Delete {FILE} in the private repository and make "
                                    "it again.")
        if data["version"] != VERSION:
            raise ValueError("version")
        records = [_record(x) for x in data["records"]]
        if len({(r.booking, r.attempt) for r in records}) != len(records):
            raise ValueError("twice")
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise LedgerUnavailable("The booking record can't be read, so nothing is paid. Its earlier versions are in the history of "
                                "the private repository.") from None
    return records


# ---------------------------------------------------------------- the file on GitHub
def _version(content: bytes) -> str:
    """The version GitHub gives a file with this content (git's blob id)."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


class GitHubFile:
    """One file of a private repository, read and replaced by version."""

    def __init__(self, repo: str, token: str):
        self.repo, self.__token, self._private = repo, token, False

    def __repr__(self) -> str:
        return "GitHubFile(token hidden)"

    def __reduce__(self):
        raise TypeError("The connection to the booking record can't be stored or copied.")

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.__token}", "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28", "Cache-Control": "no-cache"}

    def _get(self, url: str):
        try:
            return requests.get(url, headers=self._headers(), timeout=TIMEOUT, allow_redirects=False)
        except requests.RequestException:
            raise LedgerUnavailable("GitHub can't be reached, so the booking record can't be read. Nothing is paid without "
                                    "it.") from None

    @staticmethod
    def _object(response) -> dict:
        try:
            data = response.json()
        except (ValueError, RecursionError):                  # the second one: nested more deeply than Python can read
            data = None
        if not isinstance(data, dict):
            raise LedgerUnavailable("GitHub's answer about the booking record can't be read. Nothing is paid without it.")
        return data

    def check_private(self) -> None:
        """Raise unless GitHub says that the repository is private. Asked again before every claim."""
        r = self._get(f"{GITHUB}/repos/{self.repo}")
        if r.status_code == 401:
            raise LedgerUnavailable(f"GitHub did not accept {TOKEN_SECRET}. It may have expired: make a new one.")
        if r.status_code != 200:
            raise LedgerUnavailable(f"The repository in {REPO_SECRET} can't be opened with {TOKEN_SECRET} (HTTP {r.status_code}).")
        if self._object(r).get("private") is not True:
            raise LedgerUnavailable(f"The repository in {REPO_SECRET} is not private, so it is not used. Make it private first.")
        self._private = True

    def read(self) -> tuple[str, str]:
        """(text, version) of the file."""
        if not self._private:
            self.check_private()
        r = self._get(f"{GITHUB}/repos/{self.repo}/contents/{FILE}")
        if r.status_code == 404:
            raise LedgerMissing("The booking record has not been made yet, or it is gone.")
        if r.status_code != 200:
            raise LedgerUnavailable(f"GitHub did not give the booking record (HTTP {r.status_code}). Nothing is paid without it.")
        data = self._object(r)
        try:
            content = base64.b64decode(data["content"]) if data.get("encoding") == "base64" else None
            text = content.decode("utf-8")
        except (KeyError, TypeError, AttributeError, binascii.Error, UnicodeDecodeError):
            text = None
        if text is None or data.get("sha") != _version(content):
            raise LedgerUnavailable("GitHub's answer about the booking record can't be read. Nothing is paid without it.")
        return text, data["sha"]

    def write(self, text: str, version: str | None) -> None:
        """Replace exactly ``version`` of the file, or make the file if ``version`` is None. ``_Conflict``: nothing was
        written, because the file is another one by now. ``LedgerUnavailable``: it may or may not have been written."""
        content = text.encode("utf-8")
        body = {"message": "Booking record", "content": base64.b64encode(content).decode("ascii")}
        if version is not None:
            body["sha"] = version
        try:
            r = requests.put(f"{GITHUB}/repos/{self.repo}/contents/{FILE}", json=body, headers=self._headers(),
                             timeout=TIMEOUT, allow_redirects=False)
        except requests.RequestException:
            raise LedgerUnavailable("GitHub did not answer while the booking record was being saved.") from None
        if r.status_code in (409, 422):
            raise _Conflict
        if r.status_code == 403:
            raise LedgerUnavailable(f"{TOKEN_SECRET} may not write to the private repository. It needs Contents: Read and write.")
        saved = self._object(r).get("content") if r.status_code in (200, 201) else None
        if not isinstance(saved, dict) or saved.get("sha") != _version(content):
            raise LedgerUnavailable(f"GitHub did not confirm that the booking record was saved (HTTP {r.status_code}).")


# ---------------------------------------------------------------- the record itself
class Ledger:
    """Every paid request. ``file`` needs ``read``, ``write`` and ``check_private`` as ``GitHubFile`` has them."""

    def __init__(self, file, pause: Callable[[float], None] = time.sleep):
        self._file, self._pause = file, pause

    def create(self) -> None:
        """Make the empty record. Only on the owner's word: a file that is gone may have held a block.

        On the way it is tried out that GitHub really refuses a writer who has not read the newest version, since everything
        rests on that. The trial texts are no valid record, so a trial that goes wrong leaves a file nobody can pay with."""
        self._file.check_private()
        started = json.dumps({"version": UNFINISHED})
        try:
            self._file.write(started, None)
        except _Conflict:
            raise LedgerUnavailable("The booking record is already there. Open the page again.") from None
        first, wrong = _version(started.encode()), json.dumps({"version": UNFINISHED, "wrong": True})
        self._must_refuse(wrong, None)
        self._must_refuse(wrong, _version(b"another text"))
        self._file.write(_dump([]), first)
        self._must_refuse(wrong, first)

    def _must_refuse(self, text: str, version: str | None) -> None:
        try:
            self._file.write(text, version)
        except _Conflict:
            return
        raise LedgerUnavailable("GitHub did not refuse an outdated change, so this record would not be safe. It is not used.")

    def records(self) -> list[Record]:
        """The newest first."""
        return sorted(_load(self._file.read()[0]), key=lambda r: r.at, reverse=True)

    def claim(self, booking: str, bookmaker: str, picks: tuple[str, ...], odds: str, now: datetime, after: int,
              another: bool = False, warnings: tuple[str, ...] = ()) -> Record:
        """Save the right to send ONE paid request for ``booking``, or raise with nothing to pay.

        ``after``: the last attempt the owner knew of when confirming (0: none). A second tap, a second tab or another
        process confirmed the same ``after`` and finds it taken. ``another``: the owner wants one more code although
        there is one. ``warnings``: what the owner should know already. Returns only when the claim is saved for certain."""
        self._file.check_private()
        for i in range(TRIES):
            text, version = self._file.read()
            records = _load(text)
            allowed(records, booking, after, another)
            mine = Record(booking, after + 1, bookmaker, picks, odds, now, uuid.uuid4().hex, warnings=warnings)
            try:
                self._file.write(_dump([*_pruned(records, now), mine]), version)
            except _Conflict:                      # somebody wrote since the read: look again
                self._pause(0.2 * (i + 1))
                continue
            except LedgerUnavailable:              # saved or not: the look below decides
                pass
            if self._is_saved(mine):
                return mine
            self._give_back(mine)
            raise LedgerUnavailable("The booking record could not be saved for certain, so no code was requested. Try again in a "
                                    "minute.")
        raise LedgerUnavailable("The booking record is being changed by something else. No code was requested.")

    def _is_saved(self, mine: Record) -> bool:
        for i in range(3):
            try:
                if mine in _load(self._file.read()[0]):
                    return True
            except LedgerUnavailable:
                pass
            self._pause(0.5 * (i + 1))
        return False

    def _give_back(self, mine: Record) -> None:
        """No request was sent for this claim: say so if the record can be reached. If not, it blocks until it is cleared."""
        try:
            self.finish(mine, FAILED, message=NOT_SAVED)
        except LedgerUnavailable:
            pass

    def finish(self, record: Record, status: str, warnings: tuple[str, ...] = (), **found) -> Record:
        """Write what became of a request; returns the record as it is saved now. An outcome that is already known stays, and so does every
        warning that is saved already: new ones come behind it. ``UNKNOWN`` is no outcome, so its warnings are added to a known one too."""
        problem = LedgerUnavailable("The booking record could not be saved.")
        for i in range(TRIES):
            try:
                text, version = self._file.read()
                records = _load(text)
                at = next((n for n, r in enumerate(records) if (r.booking, r.attempt, r.nonce) ==
                           (record.booking, record.attempt, record.nonce)), None)
                if at is None:
                    raise LedgerUnavailable("This request is not in the booking record.")
                old, more = records[at], together(records[at].warnings, warnings)
                if status in _NEXT[old.status]:
                    new = replace(old, status=status, warnings=more, **found)
                else:
                    new = replace(old, warnings=more) if status == UNKNOWN else old
                if new == old:
                    return old
                records[at] = new
                self._file.write(_dump(records), version)
                return new
            except _Conflict:
                pass
            except LedgerUnavailable as e:
                problem = e
            self._pause(0.2 * (i + 1))
        raise problem


def together(*warnings: tuple[str, ...]) -> tuple[str, ...]:
    """All these warnings in their order, each of them once."""
    return tuple(dict.fromkeys(text for some in warnings for text in some))


def latest(records: list[Record], booking: str) -> Record | None:
    return max((r for r in records if r.booking == booking), key=lambda r: r.attempt, default=None)


def allowed(records: list[Record], booking: str, after: int, another: bool) -> None:
    """Raise unless a new paid request for ``booking`` is allowed, given what the owner knew."""
    if any(r.booking == booking and r.status in BLOCKING for r in records):
        raise UnresolvedRequest("An earlier request for these picks has no known outcome, so no new one is sent. Look it up below.")
    last = latest(records, booking)
    if (last.attempt if last else 0) != after:
        raise AlreadyRequested("A request for these picks was already made with this confirmation. See \"Your codes\" below.")
    if last and last.status == CREATED and another is not True:
        raise AlreadyRequested("You already have a code for these picks. Tick the box to pay for another one.")


def _pruned(records: list[Record], now: datetime) -> list[Record]:
    if len(records) < KEEP and sum(len(r.picks) for r in records) < KEEP_PICKS:
        return records
    return [r for r in records if r.status in BLOCKING or now - r.at < KEEP_FOR]


def connect(repo: str | None, token: str | None, other_repo: str | None = None, other_tokens: tuple = ()) -> Ledger:
    """The ledger of the app's settings. Raises ``LedgerUnavailable`` if they are missing or point at the app's own data."""
    if not repo or not token:
        missing = " and ".join(n for n, v in ((REPO_SECRET, repo), (TOKEN_SECRET, token)) if not v)
        raise LedgerUnavailable(f"The private booking record is not set up: add {missing} in Streamlit Secrets.")
    if not _REPO.fullmatch(repo):
        raise LedgerUnavailable(f"{REPO_SECRET} must look like name/repository.")
    if not re.fullmatch(r"[\x21-\x7e]{8,512}", token):
        raise LedgerUnavailable(f"{TOKEN_SECRET} is unreadable.")
    if other_repo and repo.casefold() == other_repo.strip().casefold():
        raise LedgerUnavailable(f"{REPO_SECRET} is the repository of the app's own data. Use a private one that holds nothing else.")
    if token in other_tokens:
        raise LedgerUnavailable(f"{TOKEN_SECRET} is a token of the app's own data. Make one that only reaches the private repository.")
    return Ledger(GitHubFile(repo, token))


def from_settings(secret: Callable[[str], str | None]) -> Ledger:
    def own(name: str) -> str | None:
        return secret(name) or os.environ.get(name)
    return connect(secret(REPO_SECRET), secret(TOKEN_SECRET), own("NBA_EDGE_STORAGE_REPO"),
                   tuple(t for t in (own("NBA_EDGE_STORAGE_TOKEN"), own("NBA_EDGE_STORAGE_WRITE_TOKEN")) if t))
