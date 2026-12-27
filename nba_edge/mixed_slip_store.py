"""Saved mixed SportyBet slips (phase 3): the booking-code records the user saves from the Mixed SportyBet Slip page.

Records are built by ``mixed_slip.new_record`` (legs, sides, kick-offs, model probability, the app's reference price
and the SportyBet odds the user typed, kept apart, and the booking code exactly as pasted, marked as not checked with
SportyBet). They live in their own file and nothing else is read-modify-written here: saved accumulators, research
notes, NBA and football predictions and settlements are never touched. The database schema is not changed either:
the app's database copy is replaced at every data refresh and only the pipeline uploads it, so a table written by
the app would be lost.

Storage:
  * cloud: ``mixed_slips.json`` on the private data-store release. Reading uses the app's read token; writing needs
    ``NBA_EDGE_STORAGE_WRITE_TOKEN`` (without it saving is switched off, exactly like saved accumulators);
  * local: ``data/mixed_slips.json`` (``NBA_EDGE_MIXED_SLIPS_PATH``).

Concurrent saves never overwrite each other silently. Every change is read -> change -> replace only if the file is
still the version that was read:
  * cloud: the file's asset id is its version. The new file is uploaded under a unique temporary name, then the old
    asset is deleted by its id. GitHub lets only one caller delete a given asset, so a second writer that read the
    same version gets "not found", removes its own upload and starts again from the newest file. A first file is
    only created when none exists. While another save is between deleting the old file and renaming the new one,
    readers wait instead of taking the missing file for "no slips";
  * local: an exclusive lock file around the check and an atomic file replace.
A change that keeps meeting other saves is refused ("nothing was saved"), never forced, and after writing the file is
read back to confirm the change is there. A file that cannot be read is never replaced.

Actual return (phase 4): ``set_return`` records what SportyBet paid for one saved slip with the same read -> change ->
replace, changing only that slip's ``actual_return``; ``set_stake`` does the same for the stake, which is often only known
once the bet is placed. The pipeline reads this file (``load``) to send one phone message when a slip's result comes in; it
never writes it.

Duplicates: a booking code that is already saved (exactly the same text, removed slips aside) is refused. The same
selections saved under another code are allowed (re-booking is normal) and reported as a warning.
No network requests other than the data store; nothing here talks to SportyBet or creates a booking code.

The same reading and saving serves other small lists the user keeps (``nba_edge.price_record``): a ``StoredFile`` names
the file and how to read it; everything defaults to the saved slips.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from nba_edge import mixed_slip as M

ASSET = "mixed_slips.json"
ATTEMPTS = 4            # read -> change -> replace rounds before a change is refused
WAIT_SECONDS = 1.5      # pause between rounds, and while another save is renaming its new file
PENDING_WAITS = 4       # how many pauses a reader waits for another save to finish renaming
LOCK_TIMEOUT = 10.0     # local: seconds to wait for the lock file
LOCK_STALE = 120.0      # local: a lock file older than this was left by a crashed save


@dataclass(frozen=True)
class StoredFile:
    """One user-kept list on the data store (cloud) or in the data folder (local)."""
    asset: str                                  # file name
    env: str                                    # environment variable that overrides the local path
    noun: str                                   # what messages call it
    loads: Callable[[str | None], list[dict]]   # strict reading; raises ValueError on damaged data


SLIPS = StoredFile(ASSET, "NBA_EDGE_MIXED_SLIPS_PATH", "saved slips", M.loads_records)


class StoreError(RuntimeError):
    """The saved slips could not be read or written; nothing was changed."""


class ConflictError(StoreError):
    """Another save changed the file at the same time."""


class DuplicateSlip(ValueError):
    """The booking code is already saved."""


# ---------------------------------------------------------------- where the file lives

def cloud() -> bool:
    from nba_edge.cloud import storage
    return storage.configured()


def can_save() -> bool:
    """Cloud: only with the write token (the read-only token cannot change the data store). Local: always."""
    return bool(os.environ.get("NBA_EDGE_STORAGE_WRITE_TOKEN")) if cloud() else True


def _local_path(f: StoredFile = SLIPS) -> Path:
    from nba_edge.config import DATA_DIR
    return Path(os.environ.get(f.env) or DATA_DIR / f.asset)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------- local file

def _digest(data: bytes | None) -> str | None:
    return hashlib.sha256(data).hexdigest() if data is not None else None


@contextmanager
def _local_lock(path: Path) -> Iterator[None]:
    lock = path.with_name(path.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + LOCK_TIMEOUT
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE:
                    lock.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise ConflictError("Another save is still writing this file.") from None
            time.sleep(0.05)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)


def _local_read(f: StoredFile = SLIPS) -> tuple[list[dict], str | None]:
    p = _local_path(f)
    data = p.read_bytes() if p.exists() else None
    try:
        records = f.loads(data.decode("utf-8") if data is not None else None)
    except (ValueError, UnicodeDecodeError) as exc:
        raise StoreError(f"The {f.noun} file is damaged ({exc}), so it was left as it is.") from exc
    return records, _digest(data)


def _local_replace(records: list[dict], version: str | None, f: StoredFile = SLIPS) -> None:
    p = _local_path(f)
    text = M.dumps_records(records)
    with _local_lock(p):
        current = _digest(p.read_bytes()) if p.exists() else None
        if current != version:
            raise ConflictError(f"The {f.noun} changed while you were saving.")
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(tmp, p)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


# ---------------------------------------------------------------- cloud (data-store release)

@contextmanager
def _write_token() -> Iterator[None]:
    from nba_edge.cloud import storage
    token = os.environ.get("NBA_EDGE_STORAGE_WRITE_TOKEN")
    if not token:
        raise StoreError("Saving needs the NBA_EDGE_STORAGE_WRITE_TOKEN secret.")
    storage._TOKEN_OVERRIDE.append(token)
    try:
        yield
    finally:
        storage._TOKEN_OVERRIDE.pop()


def _api(method: str, url: str, what: str, **kw):
    """One small GitHub call, retried when the connection drops or GitHub answers 5xx. Returns (response, retried):
    the response whatever its status, so the caller can tell "not found" (another save got there first) from success,
    and whether an earlier try was cut off (its reply lost, so it may have gone through)."""
    from nba_edge.cloud import storage
    cut_off = False
    for attempt in range(1, storage.ATTEMPTS + 1):
        try:
            r = getattr(storage.requests, method)(url, headers=storage._headers(), timeout=30, **kw)
        except storage.RequestException as exc:
            cut_off = True
            if attempt == storage.ATTEMPTS:
                raise StoreError(f"{what} failed: {type(exc).__name__}: {exc}") from exc
        else:
            if r.status_code < 500 or attempt == storage.ATTEMPTS:
                return r, cut_off
        time.sleep(storage.RETRY_DELAY * attempt)
    raise AssertionError("unreachable")


def _release() -> dict:
    from nba_edge.cloud import storage
    release = storage.get_release()
    if release is None:
        raise StoreError("The data store was not found, so saved slips cannot be read.")
    return release


def _uploaded(release: dict) -> list[dict]:
    from nba_edge.cloud import storage
    return [a for a in storage._assets(release) if a.get("state", "uploaded") == "uploaded"]


def _pending(assets: list[dict], f: StoredFile = SLIPS) -> list[dict]:
    """Uploads of this file that another save has not renamed yet."""
    return [a for a in assets if a["name"].startswith(f.asset + ".") and a["name"].endswith(".part")]


def _cloud_read(f: StoredFile = SLIPS) -> tuple[list[dict], int | None]:
    from nba_edge.cloud import storage
    try:
        release = _release()
        for wait in range(PENDING_WAITS + 1):
            assets = _uploaded(release)
            exact = [a for a in assets if a["name"] == f.asset]
            if exact:
                asset = exact[0]
                with tempfile.TemporaryDirectory() as td:
                    tmp = Path(td) / f.asset
                    storage._download(asset, tmp)
                    text = tmp.read_text(encoding="utf-8")
                try:
                    return f.loads(text), asset["id"]
                except ValueError as exc:
                    raise StoreError(f"The {f.noun} file is damaged ({exc}), so it was left as it is.") from exc
            if not _pending(assets, f):
                return [], None                                   # nothing saved yet
            if wait < PENDING_WAITS:
                time.sleep(WAIT_SECONDS)                          # another save is renaming its new file
        raise StoreError(f"Another save is still updating the {f.noun} (or one was interrupted). Nothing was "
                         "changed; try again in a minute.")
    except storage.StorageError as exc:
        raise StoreError(str(exc)) from exc
    except storage.RequestException as exc:
        raise StoreError(f"network error: {type(exc).__name__}: {exc}") from exc


def _cloud_replace(records: list[dict], version: int | None, f: StoredFile = SLIPS) -> None:
    from nba_edge.cloud import storage
    with _write_token():
        try:
            release = _release()
            if version is None and any(a["name"] == f.asset for a in _uploaded(release)):
                raise ConflictError(f"Another save created the {f.noun} file first.")
            tmp_name = f"{f.asset}.{datetime.now(UTC):%Y%m%dT%H%M%S}.{uuid.uuid4().hex[:8]}.part"
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / f.asset
                src.write_text(M.dumps_records(records), encoding="utf-8")
                new = storage._retry(f"upload {f.asset}", lambda: storage._upload_once(release, tmp_name, src))
        except storage.StorageError as exc:
            raise StoreError(str(exc)) from exc
        except storage.RequestException as exc:
            raise StoreError(f"network error: {type(exc).__name__}: {exc}") from exc
        base = f"{storage.API}/repos/{storage._repo()}/releases/assets"

        def _visible() -> list[dict]:
            try:
                return _uploaded(release)
            except (storage.StorageError, storage.RequestException):
                return []

        def drop_upload() -> None:
            try:
                _api("delete", f"{base}/{new['id']}", f"remove the unused upload {tmp_name}")
            except StoreError:
                pass   # a leftover upload is harmless: readers only read the file with the exact name

        if version is not None:
            r, cut_off = _api("delete", f"{base}/{version}", f"replace {f.asset}")
            # "not found" means another save replaced the version this change was based on - unless an earlier try
            # was cut off, which may itself have deleted it: then go on and rename (a clash shows up as a 422 below)
            if r.status_code == 404 and not cut_off:
                drop_upload()
                raise ConflictError(f"The {f.noun} changed while you were saving.")
            if r.status_code >= 400 and r.status_code != 404:
                drop_upload()
                raise StoreError(f"replace {f.asset} failed: HTTP {r.status_code}")
        r, _ = _api("patch", f"{base}/{new['id']}", f"rename {tmp_name}", json={"name": f.asset})
        if r.status_code == 422:
            named = [a for a in _visible() if a["name"] == f.asset]
            if any(a["id"] == new["id"] for a in named):
                return                       # an earlier, cut-off try of this rename went through
            if named:
                # another save's file already has the name, so this change was based on an older version
                drop_upload()
                raise ConflictError(f"The {f.noun} changed while you were saving.")
        if r.status_code >= 400:
            # the old file is gone and the new one keeps every record under its temporary name: never delete it
            raise StoreError(f"Saving was interrupted (HTTP {r.status_code}). Your records are safe in {tmp_name} on "
                             "the data store; nothing else was changed.")


# ---------------------------------------------------------------- reading and changing

def _read(f: StoredFile = SLIPS) -> tuple[list[dict], object]:
    return _cloud_read(f) if cloud() else _local_read(f)


def _replace(records: list[dict], version: object, f: StoredFile = SLIPS) -> None:
    extra = () if f is SLIPS else (f,)
    if cloud():
        _cloud_replace(records, version, *extra)   # type: ignore[arg-type]
    else:
        _local_replace(records, version, *extra)   # type: ignore[arg-type]


def _change(change: Callable[[list[dict]], list[dict]], landed: Callable[[list[dict]], bool],
            f: StoredFile = SLIPS) -> list[dict]:
    """read -> change -> replace only if unchanged, then read back. Repeats from the newest file when another save
    got there first; refuses after ATTEMPTS rounds. ``change`` may raise (e.g. DuplicateSlip) to stop."""
    if not can_save():
        raise StoreError("Saving needs the NBA_EDGE_STORAGE_WRITE_TOKEN secret.")
    for attempt in range(1, ATTEMPTS + 1):
        records, version = _read(f)
        new = change([dict(r) for r in records])
        try:
            _replace(new, version, f)
        except ConflictError:
            if attempt == ATTEMPTS:
                raise ConflictError(f"Other saves kept changing the {f.noun} at the same time, so nothing was "
                                    "saved. Try again.") from None
            time.sleep(WAIT_SECONDS)
            continue
        back, _ = _read(f)
        if landed(back):
            return back
        if attempt == ATTEMPTS:
            raise ConflictError("The change could not be confirmed after saving. Reload the page to check.")
        time.sleep(WAIT_SECONDS)
    raise AssertionError("unreachable")


def _active(records: list[dict]) -> list[dict]:
    return [r for r in records if not r.get("removed_at")]


def _selection(record: dict) -> frozenset:
    return frozenset((leg.get("key"), leg.get("side")) for leg in record.get("legs", []))


def find_duplicate(records: list[dict], booking_code: str) -> dict | None:
    """A saved (not removed) slip with exactly this booking code."""
    return next((r for r in _active(records) if r.get("booking_code") == booking_code), None)


def same_selection(records: list[dict], record: dict) -> dict | None:
    """A saved (not removed) slip with exactly the same legs and sides as ``record``."""
    sel = _selection(record)
    return next((r for r in _active(records) if _selection(r) == sel), None)


def load(include_removed: bool = False) -> list[dict]:
    """Saved slips, newest first. Raises StoreError when the file cannot be read (it is then never replaced)."""
    records, _ = _read()
    records = records if include_removed else _active(records)
    return sorted(records, key=lambda r: str(r.get("created_at", "")), reverse=True)


def save(record: dict) -> dict:
    """Store one record from ``mixed_slip.new_record``. Returns {"record", "warning"}. Raises DuplicateSlip when the
    booking code is already saved, ConflictError when other saves kept interfering, StoreError otherwise."""
    if not isinstance(record, dict) or not record.get("legs"):
        raise ValueError("Only a complete slip can be saved.")
    M.loads_records(M.dumps_records([record]))          # same completeness checks as reading back
    code = M.normalize_booking_code(record.get("booking_code"))
    if code != record["booking_code"]:
        raise ValueError("The booking code must be stored exactly as checked.")
    warning: list[str] = []

    def change(records: list[dict]) -> list[dict]:
        if any(r.get("id") == record["id"] for r in records):
            return records                               # already stored (e.g. a repeat after a lost reply)
        dup = find_duplicate(records, code)
        if dup is not None:
            raise DuplicateSlip(f"Booking code {code} is already saved (saved {M.kickoff_gh(dup.get('created_at'))} "
                                "Ghana time). Nothing was saved.")
        same = same_selection(records, record)
        warning[:] = ([f"You saved these same selections before under booking code {same.get('booking_code')}. "
                       "Both slips are kept."] if same is not None else [])
        return records + [record]

    _change(change, lambda back: any(r.get("id") == record["id"] for r in back))
    return {"record": record, "warning": warning[0] if warning else None}


def remove(slip_id: str) -> None:
    """Hide a saved slip. It stays in the file, marked removed, and its booking code can be saved again."""
    def change(records: list[dict]) -> list[dict]:
        hit = [r for r in records if r.get("id") == slip_id]
        if not hit:
            raise StoreError("That slip is no longer saved.")
        for r in hit:
            r.setdefault("removed_at", _now())
        return records

    _change(change, lambda back: all(r.get("removed_at") for r in back if r.get("id") == slip_id))


def set_return(slip_id: str, amount: float | None) -> dict:
    """Record what SportyBet actually paid for a saved slip (0 for a lost slip), or clear it with ``None``. Only that
    slip's ``actual_return`` changes; every other field and slip is kept as it is. Returns the updated slip."""
    if amount is not None:
        value = M._number(amount)
        if value is None or value < 0:
            raise ValueError("The return must be an amount of 0 or more.")
        amount = round(value, 2)
    return _set(slip_id, "actual_return", amount)


def set_stake(slip_id: str, amount: float | None) -> dict:
    """Record what the user staked on a saved slip, or clear it with ``None``. Changes only that slip's ``stake``."""
    if amount is not None:
        amount = M._number(amount)
        if amount is None or round(amount, 2) <= 0:
            raise ValueError("The stake must be a positive amount.")
        amount = round(amount, 2)
    return _set(slip_id, "stake", amount)


def _set(slip_id: str, field: str, amount: float | None) -> dict:
    def change(records: list[dict]) -> list[dict]:
        hit = [r for r in _active(records) if r.get("id") == slip_id]
        if not hit:
            raise StoreError("That slip is no longer saved.")
        for r in hit:
            r[field] = amount
        return records

    back = _change(change, lambda back: any(r.get("id") == slip_id and r.get(field) == amount for r in _active(back)))
    return next(r for r in back if r.get("id") == slip_id and not r.get("removed_at"))
