"""Football odds history going forward (free ESPN feed, read-only towards bookmakers).

ESPN's scoreboard carries an opening price and the current price, but only the latest row is kept in league_games,
so opening odds and line movement for football were lost. ``record`` keeps, per soccer fixture before kickoff:
the feed's opening price once, and the current price each time it changes. Switch off with
NBA_EDGE_FOOTBALL_ODDS_HISTORY=0. Recording only: nothing reads it to make picks.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.leagues import LEAGUES

PRICE = ("ml_home", "ml_draw", "ml_away", "total_line", "total_over", "total_under")


def enabled() -> bool:
    return os.environ.get("NBA_EDGE_FOOTBALL_ODDS_HISTORY", "1").strip().lower() not in ("0", "false", "no", "off")


def _same(a: dict, b: dict) -> bool:
    return all((a.get(k) is None and b.get(k) is None) or a.get(k) == b.get(k) for k in PRICE)


def record(league: str, rows: list[dict], db_path: Path | None = None, now: datetime | None = None) -> int:
    """Store opening / changed current prices for scheduled soccer fixtures. Returns rows written."""
    if not enabled() or not LEAGUES.get(league, {}).get("three_way") or not rows:
        return 0
    init_db(db_path)
    at = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    pre = [r for r in rows if r and r.get("status") == "scheduled" and r.get("odds_provider")]
    if not pre:
        return 0
    ids = sorted({str(r["game_id"]) for r in pre})
    have = read_sql(f"SELECT * FROM football_odds_history WHERE league=? AND game_id IN ({','.join('?' * len(ids))}) "
                    "ORDER BY recorded_at", (league, *ids), path=db_path)
    last = {(g, k): d.iloc[-1].to_dict() for (g, k), d in have.groupby(["game_id", "kind"])} if len(have) else {}
    out = []
    for r in pre:
        gid = str(r["game_id"])
        cur = {k: r.get(k) for k in PRICE}
        op = {"ml_home": r.get("open_ml_home"), "ml_draw": r.get("open_ml_draw"), "ml_away": r.get("open_ml_away"),
              "total_line": r.get("open_total_line"), "total_over": r.get("open_total_over"),
              "total_under": r.get("open_total_under")}
        if (gid, "open") not in last and any(op[k] is not None for k in ("ml_home", "ml_away", "total_over")):
            out.append((league, gid, "open", at, r.get("odds_provider"), *(op[k] for k in PRICE)))
        prev = last.get((gid, "current"))
        if any(cur[k] is not None for k in ("ml_home", "ml_away", "total_over")) and (
                prev is None or not _same({k: (None if pd.isna(prev[k]) else prev[k]) for k in PRICE}, cur)):
            out.append((league, gid, "current", at, r.get("odds_provider"), *(cur[k] for k in PRICE)))
    if out:
        with get_connection(db_path) as conn:
            conn.executemany("INSERT OR IGNORE INTO football_odds_history(league, game_id, kind, recorded_at, provider, "
                             f"{', '.join(PRICE)}) VALUES ({','.join('?' * (5 + len(PRICE)))})", out)
    return len(out)


def load(db_path: Path | None = None, league: str | None = None, game_id: str | None = None) -> pd.DataFrame:
    try:
        q, a = "SELECT * FROM football_odds_history WHERE 1=1", []
        if league:
            q, a = q + " AND league=?", [*a, league]
        if game_id:
            q, a = q + " AND game_id=?", [*a, str(game_id)]
        return read_sql(q + " ORDER BY league, game_id, recorded_at, kind DESC", tuple(a), path=db_path)
    except Exception:  # noqa: BLE001 - older database
        return pd.DataFrame()
