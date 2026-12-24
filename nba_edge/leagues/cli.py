"""Other leagues: data and backtests (tennis: ``scripts/tennis_ratings.py``).

    python -m nba_edge.leagues.cli backfill ncaab --start 2025-11-03 --end 2026-04-06
    python -m nba_edge.leagues.cli refresh ncaab                 # yesterday .. +2 days (results, fixtures, odds)
    python -m nba_edge.leagues.cli backtest ncaab --seasons 2026  # walk-forward, earlier games only
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from nba_edge.leagues import LEAGUES, TENNIS, espn, model, store


def refresh(league: str, db_path=None, today: date | None = None, back: int = 1, ahead: int = 2) -> dict:
    today = today or datetime.now(UTC).astimezone(ZoneInfo("America/New_York")).date()  # scoreboard dates are ET
    rows = espn.fetch_range(league, today - timedelta(days=back), today + timedelta(days=ahead))
    return {"games": store.upsert_games(rows, db_path)}


def main(argv: list[str] | None = None) -> int:
    leagues = sorted(set(LEAGUES) - set(TENNIS))
    ap = argparse.ArgumentParser(prog="python -m nba_edge.leagues.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill")
    b.add_argument("league", choices=leagues)
    b.add_argument("--start", type=date.fromisoformat, required=True)
    b.add_argument("--end", type=date.fromisoformat, required=True)
    r = sub.add_parser("refresh")
    r.add_argument("league", choices=leagues)
    t = sub.add_parser("backtest")
    t.add_argument("league", choices=leagues)
    t.add_argument("--seasons", type=int, nargs="+", required=True)
    t.add_argument("--min-games", type=int, default=0, help="only games where both teams played this many")
    args = ap.parse_args(argv)
    if args.cmd == "backfill":
        rows = espn.fetch_range(args.league, args.start, args.end)
        print(json.dumps({"games": store.upsert_games(rows)}))
    elif args.cmd == "refresh":
        print(json.dumps(refresh(args.league)))
    else:
        games = store.load_games(args.league)
        bt = model.backtest(games, args.seasons, model.params_for(args.league), args.min_games)
        print(json.dumps(model.metrics(bt), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
