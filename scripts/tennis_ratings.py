"""Tennis: the past matches, the test of docs/audit/11_TENNIS.md once more, and the file the app's ratings start from.

    python scripts/tennis_ratings.py download matches.jsonl.gz    # ESPN's free board, every third day since 2019: some minutes
    python scripts/tennis_ratings.py test matches.jsonl.gz        # 2025 and later, every day predicted from the days before it
    python scripts/tennis_ratings.py write matches.jsonl.gz       # nba_edge/leagues/tennis_start.csv

Every step uses the app's own reader, ratings and formula (``nba_edge/leagues/tennis.py``); no database is touched. The app
adds the matches after the file's last day by itself, so the file does not have to be written again.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_edge.leagues import tennis as T

TEST_FROM = 2025
GUESS = {"atp": 0.890, "wta": 0.901}      # the weight of the 12-month guess, fitted on 2021-2024


def download(path: str) -> None:
    today = datetime.now(UTC).date()
    days = [T.EPOCH + timedelta(days=i) for i in range(0, (today - T.EPOCH).days, T.STRIDE)] + [today]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"until": (today - timedelta(days=2)).isoformat()}) + "\n")      # that day's matches are over
        for league in T.EVENTS:
            rows, _ = T.fetch(league, days)
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            print(f"{league}: {len(rows):,} matches")


def load(path: str) -> tuple[date, dict[str, list[dict]]]:
    out = {league: [] for league in T.EVENTS}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        until = date.fromisoformat(json.loads(next(f))["until"])
        for line in f:
            r = json.loads(line)
            t = pd.Timestamp(r["tipoff_utc"])
            out[r["league"]].append(r | {"t": t, "day": T.day_number(t)})
    for rows in out.values():
        rows.sort(key=lambda m: (m["t"], m["game_id"]))
    return until, out


def walk(league: str, rows: list[dict]) -> pd.DataFrame:
    """Every finished match the app would have shown: its season, the chance of the first player, the guess from the last 12
    months, and whether the first player won."""
    ratings, once, form, out, at = T.Ratings(), T.Ratings(), {}, [], 0
    for m in rows:
        while at < len(rows) and rows[at]["day"] < m["day"]:
            x, at = rows[at], at + 1
            T.add_match(ratings, x)
            if x["status"] == "final" and x["winner"]:
                for side in ("home", "away"):
                    form.setdefault(x[f"{side}_id"], []).append((x["day"], x["winner"] == side))
        both, day = (m["home_id"], m["away_id"]), m["day"]
        if m["status"] != "final" or not m["winner"] or once.twice(m["t"], *both, (m["home_games"], m["away_games"])):
            continue
        if not all(ratings.known(p, day) for p in both):
            continue
        a, b = (ratings.rating(p, m["surface"], day) for p in both)
        year = [[won for d, won in form.get(p, []) if d >= day - 365] for p in both]
        odds = [np.log((sum(w) + 1) / (len(w) - sum(w) + 1)) for w in year]
        guess = 1 / (1 + np.exp(-GUESS[league] * (odds[0] - odds[1])))
        out.append((m["season"], T.chance(league, a - b, m["best_of"]), guess, m["winner"] == "home"))
    return pd.DataFrame(out, columns=["season", "p", "guess", "won"]).astype({"won": float})


def loss(p: pd.Series, won: pd.Series) -> float:
    return float(-(won * np.log(p) + (1 - won) * np.log(1 - p)).mean())


def test(path: str) -> None:
    for league, rows in load(path)[1].items():
        d = walk(league, rows)
        d = d[d["season"] >= TEST_FROM].assign(stated=lambda x: np.maximum(x["p"], 1 - x["p"]),
                                               right=lambda x: np.where(x["p"] >= .5, x["won"], 1 - x["won"]))
        for season, x in d.groupby("season"):
            sure = x[x["stated"] >= .6]
            print(f"{league} {season}: {len(x):,} matches, log loss {loss(x['p'], x['won']):.4f} (12-month guess "
                  f"{loss(x['guess'], x['won']):.4f}, 50/50 0.6931), {x['right'].mean():.1%} right; {len(sure):,} picks of 60% or "
                  f"more: stated {sure['stated'].mean():.1%}, won {sure['right'].mean():.1%}")


def write(path: str, to: Path = T.START_FILE, until: date | None = None) -> None:
    last, tours = load(path)
    until = until or last
    with open(to, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["every match up to", until.isoformat()])
        out.writerow(["league", "player", "rating", "matches", "last", "finished",
                      *(x for s in T.SURFACES for x in (s, f"{s}_matches"))])
        for league, rows in tours.items():
            r = T.Ratings()
            for m in rows:
                if m["day"] <= (until - T.EPOCH).days:
                    T.add_match(r, m)
            for player in sorted(r.overall, key=int):
                on = [r.on.get((player, s), (T.NEW, 0)) for s in T.SURFACES]
                out.writerow([league, player, f"{r.overall[player][0]:.2f}", r.overall[player][1], r.last[player],
                              " ".join(map(str, r.finished.get(player, ()))),
                              *(x for s, n in on for x in (f"{s:.2f}" if n else "", n))])
            print(f"{league}: {len(r.overall):,} players, matches up to {until}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("download", "test", "write"):
        raise SystemExit(__doc__)
    {"download": download, "test": test, "write": write}[sys.argv[1]](sys.argv[2])
