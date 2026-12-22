"""NBA games the pipeline never predicted (upgrade Phase 1, fix 9).

The audit found 18 games on Dec 13-15 2026 (and 2 earlier) that tipped off with no saved prediction, because
the pipeline did not run in time. Those games simply vanished from the record, which made the tracker look
complete. This module lists them and raises a phone alert while there is still time to act:

* missed  - a game that tipped off (not postponed or cancelled, not preseason) with no prediction from any
  model version;
* at risk - a scheduled game tipping off within ``AT_RISK_HOURS`` that still has no prediction (predictions are
  normally made about 24 hours ahead, so this means the pipeline is behind).

Each game is alerted at most once per kind (``notification_log`` keys ``nba_gap:missed:<id>`` and
``nba_gap:risk:<id>``). Nothing here writes to the predictions table: a missed game stays missed.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from nba_edge import sportybet_names as N
from nba_edge.db import get_connection, init_db, read_sql

AT_RISK_HOURS = 6
ALERT_LOOKBACK_HOURS = 48     # missed games older than this are listed in the app but not alerted
COLS = ["game_id", "game_date", "tipoff_utc", "status", "home_team", "away_team", "home_score", "away_score"]


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _first_prediction_date(db_path) -> str | None:
    r = read_sql("SELECT MIN(game_date) d FROM predictions WHERE game_id IS NOT NULL", path=db_path)
    d = r["d"].iloc[0] if len(r) else None
    return None if d is None or pd.isna(d) else str(d)


def _unpredicted(where: str, params: tuple, db_path) -> pd.DataFrame:
    q = f"""SELECT f.game_id, f.game_date, f.tipoff_utc, f.status, f.home_team, f.away_team, f.home_score,
                   f.away_score
            FROM fixtures f
            WHERE {where} AND f.status NOT IN ('postponed', 'cancelled')
              AND COALESCE(f.game_type, 'regular') <> 'preseason'
              AND NOT EXISTS (SELECT 1 FROM predictions p WHERE p.game_id = f.game_id)
            ORDER BY f.tipoff_utc, f.game_id"""
    return read_sql(q, params, path=db_path)


def missed_games(db_path: Path | None = None, now: datetime | None = None, since: str | None = None) -> pd.DataFrame:
    """Games that tipped off with no prediction, from ``since`` (default: the date of the first saved prediction)."""
    init_db(db_path)
    now = now or datetime.now(UTC)
    since = since or _first_prediction_date(db_path)
    if since is None:
        return pd.DataFrame(columns=COLS)
    return _unpredicted("f.game_date >= ? AND f.tipoff_utc IS NOT NULL AND f.tipoff_utc <= ?",
                        (since, _iso(now)), db_path)


def at_risk_games(db_path: Path | None = None, now: datetime | None = None,
                  hours: float = AT_RISK_HOURS) -> pd.DataFrame:
    """Scheduled games tipping off within ``hours`` that still have no prediction."""
    init_db(db_path)
    now = now or datetime.now(UTC)
    return _unpredicted("f.status = 'scheduled' AND f.tipoff_utc > ? AND f.tipoff_utc <= ?",
                        (_iso(now), _iso(now + timedelta(hours=hours))), db_path)


def coverage(db_path: Path | None = None, now: datetime | None = None, since: str | None = None) -> pd.DataFrame:
    """Per game date: games played, games predicted, games missed."""
    init_db(db_path)
    now = now or datetime.now(UTC)
    since = since or _first_prediction_date(db_path)
    if since is None:
        return pd.DataFrame(columns=["game_date", "games", "predicted", "missed"])
    q = """SELECT f.game_date, COUNT(*) games,
                  SUM(CASE WHEN EXISTS (SELECT 1 FROM predictions p WHERE p.game_id = f.game_id) THEN 1 ELSE 0 END)
                  predicted
           FROM fixtures f
           WHERE f.game_date >= ? AND f.tipoff_utc IS NOT NULL AND f.tipoff_utc <= ?
             AND f.status NOT IN ('postponed', 'cancelled') AND COALESCE(f.game_type, 'regular') <> 'preseason'
           GROUP BY f.game_date ORDER BY f.game_date"""
    out = read_sql(q, (since, _iso(now)), path=db_path)
    out["missed"] = out["games"] - out["predicted"]
    return out


def gap_alert(db_path: Path | None = None, now: datetime | None = None) -> tuple[str, str, list[str]] | None:
    """(title, body, notification keys) for missed or at-risk games not alerted yet; None when nothing is new."""
    now = now or datetime.now(UTC)
    missed = missed_games(db_path, now, since=(now - timedelta(hours=ALERT_LOOKBACK_HOURS)).date().isoformat())
    missed = missed[pd.to_datetime(missed["tipoff_utc"], utc=True, errors="coerce")
                    >= pd.Timestamp(now - timedelta(hours=ALERT_LOOKBACK_HOURS))]
    risk = at_risk_games(db_path, now)
    keys = {**{f"nba_gap:missed:{g}": ("missed", g) for g in missed["game_id"]},
            **{f"nba_gap:risk:{g}": ("risk", g) for g in risk["game_id"]}}
    if not keys:
        return None
    sent = set(read_sql(f"SELECT key FROM notification_log WHERE key IN ({','.join('?' * len(keys))})",
                        tuple(keys), path=db_path)["key"])
    new = [k for k in keys if k not in sent]
    if not new:
        return None
    new_missed = missed[missed["game_id"].isin([keys[k][1] for k in new if keys[k][0] == "missed"])]
    new_risk = risk[risk["game_id"].isin([keys[k][1] for k in new if keys[k][0] == "risk"])]
    lines = []
    if len(new_missed):
        games = ", ".join(N.home_first(f"{r.away_team} @ {r.home_team}") for r in new_missed.itertuples())
        lines.append(f"**Not predicted ({len(new_missed)})**: {games}. These games started with no saved "
                     "prediction, so they are missing from the record.")
    if len(new_risk):
        games = ", ".join(N.home_first(f"{r.away_team} @ {r.home_team}") for r in new_risk.itertuples())
        lines.append(f"**No prediction yet, starting within {AT_RISK_HOURS} h ({len(new_risk)})**: {games}. "
                     "The pipeline may be behind; running it now can still save these.")
    n = len(new_missed) + len(new_risk)
    return f"⚠️ NBA predictions missing for {n} game(s)", "\n\n".join(lines), new


def mark_sent(keys: list[str], db_path: Path | None = None) -> None:
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        conn.executemany("INSERT OR IGNORE INTO notification_log(key, sent_at_utc) VALUES (?, ?)",
                         [(k, stamp) for k in keys])
