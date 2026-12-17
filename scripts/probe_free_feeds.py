"""Check the shape of the free lineup / availability feeds used by part 3 (read-only, prints structure only).

* NBA daily lineups (nba.com "Today's lineups" data): expected / confirmed starters and roster status.
* ESPN soccer game summary: starting XI, formation, substitutes (confirmed about an hour before kickoff).

Usage: python scripts/probe_free_feeds.py --db work/nba_edge.db
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ET = ZoneInfo("America/New_York")
UA = {"User-Agent": "nba-edge-ai/0.3", "Referer": "https://www.nba.com/", "Accept": "application/json"}


def shape(x, depth: int = 0, max_depth: int = 4):
    if depth >= max_depth:
        return type(x).__name__
    if isinstance(x, dict):
        return {k: shape(v, depth + 1, max_depth) for k, v in list(x.items())[:25]}
    if isinstance(x, list):
        return [shape(x[0], depth + 1, max_depth), f"... {len(x)} items"] if x else []
    return type(x).__name__


def get(url: str):
    try:
        r = requests.get(url, headers=UA, timeout=20)
        print(f"GET {url} -> {r.status_code} ({len(r.content)} bytes)", flush=True)
        return r.json() if r.ok else None
    except Exception as exc:  # noqa: BLE001
        print(f"GET {url} failed: {type(exc).__name__}: {exc}", flush=True)
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    a = ap.parse_args(argv)
    today = datetime.now(UTC).astimezone(ET).date()
    from nba_edge.players.lineups import NBA_LINEUPS_URL, parse_nba_lineups
    for d in (today - timedelta(days=1), today):
        data = get(NBA_LINEUPS_URL.format(ymd=d.strftime("%Y%m%d")))
        if data:
            print(json.dumps(shape(data), indent=1)[:3000])
            rows = parse_nba_lineups(data, fetched_at=datetime.now(UTC).isoformat())
            print(f"parsed {len(rows)} player rows; statuses: "
                  f"{sorted({(r['lineup_status'], r['roster_status'], r['starter']) for r in rows})[:12]}")
    con = sqlite3.connect(a.db)
    from nba_edge.leagues import espn
    from nba_edge.leagues.lineups import parse_soccer_summary
    for league in ("epl", "laliga"):
        for status, order in (("final", "DESC"), ("scheduled", "ASC")):
            row = con.execute(f"SELECT league, game_id, game_date FROM league_games WHERE league = ? AND status = ? "
                              f"ORDER BY game_date {order} LIMIT 1", (league, status)).fetchone()
            if not row:
                continue
            try:
                data = espn.fetch_summary(row[0], row[1])
            except Exception as exc:  # noqa: BLE001
                print(f"{status} {row}: summary failed: {type(exc).__name__}: {exc}")
                continue
            print(f"{status} {row}: top keys {list(data)}")
            print(json.dumps(shape(data.get("rosters")), indent=1)[:2500])
            if data.get("injuries"):
                print("injuries:", json.dumps(shape(data.get("injuries")), indent=1)[:1500])
            parsed = parse_soccer_summary(data, row[0], row[1], datetime.now(UTC).isoformat())
            print(f"parsed: { {k: len(v) for k, v in parsed.items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
