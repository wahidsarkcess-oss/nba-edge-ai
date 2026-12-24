"""Data health for other leagues: catch a competition that silently stops updating.

Two signals, checked after every league cycle:
* overdue games - scheduled games whose start passed more than ``OVERDUE_HOURS`` ago (tennis: 84) and are still not final,
  postponed or cancelled (ESPN changed a code, the feed broke, or results stopped arriving);
* failed cycles - the league's refresh raised an error in this pipeline run.

Each problem is sent to the phone at most once per league per US-Eastern day (``notification_log``).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.leagues import LEAGUES

OVERDUE_HOURS = 12
MIN_OVERDUE = 3          # fewer than this can be a late result or a game ESPN left unmarked


def overdue_hours(league: str) -> int:
    return LEAGUES[league].get("overdue_hours", OVERDUE_HOURS)


def overdue(league: str, db_path: Path | None = None, now: datetime | None = None) -> int:
    now = now or datetime.now(UTC)
    init_db(db_path)
    cutoff = (now - timedelta(hours=overdue_hours(league))).strftime("%Y-%m-%dT%H:%M")
    recent = (now - timedelta(days=21)).strftime("%Y-%m-%dT%H:%M")
    r = read_sql("""SELECT COUNT(*) n FROM league_games WHERE league = ? AND status IN ('scheduled', 'live')
                    AND tipoff_utc < ? AND tipoff_utc >= ?""", (league, cutoff, recent), path=db_path)
    return int(r["n"].iloc[0])


def problems(leagues: list[str], failures: dict[str, str] | None = None, db_path: Path | None = None,
             now: datetime | None = None) -> list[tuple[str, str]]:
    """[(league, message)] for leagues with overdue games or a failed cycle."""
    out = []
    for lg in leagues:
        n = overdue(lg, db_path, now)
        if n >= MIN_OVERDUE:
            out.append((lg, f"{n} games started more than {overdue_hours(lg)} h ago are still not final"))
    for lg, err in (failures or {}).items():
        out.append((lg, f"refresh failed: {err[:160]}"))
    return out


def alert_message(leagues: list[str], failures: dict[str, str] | None = None, db_path: Path | None = None,
                  now: datetime | None = None) -> tuple[str, str, list[str]] | None:
    """(title, body, notification keys) for problems not yet sent today; None when there is nothing new."""
    now = now or datetime.now(UTC)
    day = now.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    found = problems(leagues, failures, db_path, now)
    if not found:
        return None
    keys = {f"league_health:{lg}:{day}": (lg, msg) for lg, msg in found}
    init_db(db_path)
    sent = set(read_sql(f"SELECT key FROM notification_log WHERE key IN ({','.join('?' * len(keys))})",
                        tuple(keys), path=db_path)["key"])
    new = {k: v for k, v in keys.items() if k not in sent}
    if not new:
        return None
    lines = [f"**{LEAGUES[lg]['label']}**: {msg}" for lg, msg in new.values()]
    body = "\n".join(lines) + "\n\n_Data may be stale for these competitions until the feed recovers._"
    return f"⚠️ Data check: {len(new)} competition(s) not updating", body, list(new)


def mark_sent(keys: list[str], db_path: Path | None = None) -> None:
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        conn.executemany("INSERT OR IGNORE INTO notification_log(key, sent_at_utc) VALUES (?, ?)",
                         [(k, stamp) for k in keys])
