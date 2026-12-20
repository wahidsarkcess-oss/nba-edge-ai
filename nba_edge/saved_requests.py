"""Saved AI System Operator requests: the user's favourite requests kept as one-tap buttons.

Only the request text is kept (for example "6 legs for tomorrow, 2 over 1.5, 2 BTTS and 2 double chance"), never a
result: tapping a saved request runs it again on the current predictions. The list lives in the app's data store as
``operator_requests.json``, beside the saved accumulators, through the same storage and the same write token (no new
setting or secret). Without a data store, or without the write token, nothing can be saved and the page says so.

This module is the only writer of that file. The operator itself (``nba_edge.system_operator``) stays read-only.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime

ASSET = "operator_requests.json"
MAX_REQUESTS = 20
MAX_LENGTH = 300


def _write_token() -> str | None:
    return os.environ.get("NBA_EDGE_STORAGE_WRITE_TOKEN")


def available() -> bool:
    """Whether saved requests can be read here (a data store is set up)."""
    from nba_edge.cloud import storage
    return storage.configured()


def can_save() -> bool:
    """Whether a request can be saved or removed here (a data store and the app's write token)."""
    return available() and bool(_write_token())


def _clean(items) -> list[dict]:
    out = []
    for x in items if isinstance(items, list) else []:
        if isinstance(x, dict) and isinstance(x.get("text"), str) and x["text"].strip() and x.get("id"):
            out.append({"id": str(x["id"]), "text": x["text"].strip()[:MAX_LENGTH],
                        "created_at": str(x.get("created_at") or "")})
    return out


def load(token: str | None = None) -> list[dict]:
    """The saved requests, oldest first ([] without a data store). A storage error is raised for the page to show."""
    if not available():
        return []
    from nba_edge.cloud import storage
    return _clean(storage.read_json(ASSET, token=token))


def _norm(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def save(text: str, now: datetime | None = None) -> dict:
    """Keep a request (the same request twice is kept once). Returns the saved entry; ValueError explains a refusal."""
    text = " ".join(str(text or "").split())
    if not text:
        raise ValueError("There is no request to save.")
    if len(text) > MAX_LENGTH:
        raise ValueError(f"A saved request can be at most {MAX_LENGTH} characters.")
    if not can_save():
        raise ValueError("Saving requests needs the app's data store and write token, which are not set up here.")
    from nba_edge.cloud import storage
    items = load(token=_write_token())
    same = next((x for x in items if _norm(x["text"]) == _norm(text)), None)
    if same is not None:
        return same
    if len(items) >= MAX_REQUESTS:
        raise ValueError(f"You already have {MAX_REQUESTS} saved requests. Remove one first.")
    entry = {"id": uuid.uuid4().hex[:12], "text": text,
             "created_at": (now or datetime.now(UTC)).isoformat(timespec="seconds")}
    storage.write_json(ASSET, items + [entry], token=_write_token())
    return entry


def remove(request_id: str) -> bool:
    """Take a saved request off the list (it is only a shortcut). Returns whether one was removed."""
    if not can_save():
        raise ValueError("Removing saved requests needs the app's data store and write token.")
    from nba_edge.cloud import storage
    items = load(token=_write_token())
    kept = [x for x in items if x["id"] != request_id]
    if len(kept) == len(items):
        return False
    storage.write_json(ASSET, kept, token=_write_token())
    return True
