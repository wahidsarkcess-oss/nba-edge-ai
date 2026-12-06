"""Private research notes (personal workspace only; never shown in NBA EDGE Pro).

Storage, without touching the database schema:
  * cloud: a JSON asset (``research_notes.json``) on the private data-store release, written with the app's
    write token (``NBA_EDGE_STORAGE_WRITE_TOKEN``) like saved accumulators;
  * local: ``data/research_notes.json`` (the data folder is not committed).
Notes are the owner's own text; nothing here reads or changes predictions, settlements or models.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

ASSET = "research_notes.json"
MAX_LEN = 5000


def _local_path() -> Path:
    from nba_edge.config import DATA_DIR
    return Path(os.environ.get("NBA_EDGE_NOTES_PATH") or DATA_DIR / ASSET)


def _cloud() -> bool:
    from nba_edge.cloud import storage
    return storage.configured()


def can_save() -> bool:
    return bool(os.environ.get("NBA_EDGE_STORAGE_WRITE_TOKEN")) if _cloud() else True


def load(include_deleted: bool = False) -> list[dict]:
    if _cloud():
        from nba_edge.cloud import storage
        notes = storage.read_json(ASSET) or []
    else:
        p = _local_path()
        notes = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    notes = notes if include_deleted else [n for n in notes if not n.get("deleted")]
    return sorted(notes, key=lambda n: n["created_at"], reverse=True)


def _write(notes: list[dict]) -> None:
    if _cloud():
        from nba_edge.cloud import storage
        storage.write_json(ASSET, notes, token=os.environ.get("NBA_EDGE_STORAGE_WRITE_TOKEN"))
    else:
        p = _local_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(notes, indent=1), encoding="utf-8")


def add(title: str, body: str, tags: str = "", market: str | None = None, now: datetime | None = None) -> dict:
    title, body = (title or "").strip(), (body or "").strip()
    if not body:
        raise ValueError("a note needs some text")
    note = {"id": uuid.uuid4().hex[:12], "title": title[:120] or body[:60], "body": body[:MAX_LEN],
            "tags": [t.strip() for t in (tags or "").split(",") if t.strip()][:10], "market": market,
            "created_at": (now or datetime.now(UTC)).isoformat(timespec="seconds")}
    notes = load(include_deleted=True)
    notes.append(note)
    _write(notes)
    return note


def delete(note_id: str) -> None:
    notes = load(include_deleted=True)
    for n in notes:
        if n["id"] == note_id:
            n["deleted"] = True
    _write(notes)
