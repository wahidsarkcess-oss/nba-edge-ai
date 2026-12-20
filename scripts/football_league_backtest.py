"""Walk-forward check of a football competition on ESPN's public scoreboard before the app follows it (read-only:
ESPN only, nothing is written to the database).

The app's own engine (``nba_edge.leagues.model`` with ``SOCCER_DEFAULT``, the settings every untuned football
competition uses) predicts each of the last two seasons day by day from earlier games only. A competition passes
when its three-way log loss beats both base-rate yardsticks (the home / draw / away rates of the seasons before,
and of the same season in hindsight) in both seasons, on at least ``--min-games`` games.

Usage: python scripts/football_league_backtest.py den.1:7 nor.1:1 --cache work/espn_cache
       (ESPN code, then the month its season starts: 7 = Aug - May, 1 = calendar year, 8 = Sep - May)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def register(code: str, month: int) -> str:
    """A temporary, in-memory league entry so the app's ESPN parser can read this code."""
    from nba_edge.leagues import LEAGUES
    key = "check_" + code.replace(".", "_")
    LEAGUES[key] = {"label": code, "short": code, "espn_path": f"soccer/{code}", "espn_params": {"limit": "100"},
                    "season_start_month": month, "month_queries": True, "three_way": True, "kind": "league"}
    return key


def load(code: str, month: int, first: date, last: date, cache: Path | None) -> pd.DataFrame:
    from nba_edge.leagues import espn
    f = cache / f"{code}.json" if cache else None
    if f is not None and f.exists():
        return pd.DataFrame(json.loads(f.read_text()))
    key, rows, (y, m) = register(code, month), [], (first.year, first.month)
    with requests.Session() as s:
        while (y, m) <= (last.year, last.month):
            for attempt in range(3):
                try:
                    rows += espn.fetch_month(key, y, m, s)
                    break
                except requests.RequestException:
                    time.sleep(1 + attempt)
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
            time.sleep(0.15)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rows))
    return pd.DataFrame(rows)


def outcome(home, away) -> np.ndarray:
    return np.select([home > away, home == away], [0, 1], 2)


def log_loss3(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean())


def check(code: str, month: int, games: pd.DataFrame, min_games: int) -> dict:
    from nba_edge.leagues import model
    register(code, month)
    g = games.drop_duplicates("game_id")
    fin = g[g["status"] == "final"]
    if fin.empty:
        return {"code": code, "passed": False, "why": "no finished games on ESPN"}
    seasons = sorted(fin["season"].unique())
    test = [s for s in seasons if s > seasons[0]][-2:]          # the last two, each after at least one full season
    bt = model.backtest(g, test, model.SOCCER_DEFAULT)
    out = {"code": code, "games": len(fin), "seasons": {}}
    for s in test:
        b = bt[bt["season"] == s] if len(bt) else bt
        if b.empty:
            continue
        p = np.column_stack([b["home_win_prob"], b["draw_prob"], 1 - b["home_win_prob"] - b["draw_prob"]])
        y = outcome(b["home_score"], b["away_score"])
        before = fin[fin["season"] < s]
        rates_before = np.bincount(outcome(before["home_score"], before["away_score"]), minlength=3) / len(before)
        rates_same = np.bincount(y, minlength=3) / len(y)
        out["seasons"][int(s)] = {
            "games": len(b), "right": round(float((p.argmax(1) == y).mean()), 3),
            "log_loss": round(log_loss3(p, y), 3),
            "base_before": round(log_loss3(np.tile(rates_before, (len(y), 1)), y), 3),
            "base_same": round(log_loss3(np.tile(rates_same, (len(y), 1)), y), 3)}
    ss = out["seasons"].values()
    tested = sum(v["games"] for v in ss)
    beats = len(ss) == 2 and all(v["log_loss"] < min(v["base_before"], v["base_same"]) for v in ss)
    out["passed"] = bool(beats and tested >= min_games)
    out["why"] = ("beats both base rates in both seasons" if out["passed"] else
                  f"only {tested} tested games" if beats else "lost to a base rate in a season")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("competitions", nargs="+", help="ESPN code and season start month, e.g. den.1:7")
    ap.add_argument("--first", default="2023-01-01", help="first month to read (default 2023-01)")
    ap.add_argument("--last", default=date.today().isoformat(), help="last month to read (default this month)")
    ap.add_argument("--min-games", type=int, default=250)
    ap.add_argument("--cache", type=Path, default=None, help="folder to keep ESPN results between runs")
    a = ap.parse_args(argv)
    first, last = date.fromisoformat(a.first), date.fromisoformat(a.last)
    for item in a.competitions:
        code, _, month = item.partition(":")
        r = check(code, int(month or 7), load(code, int(month or 7), first, last, a.cache), a.min_games)
        print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
