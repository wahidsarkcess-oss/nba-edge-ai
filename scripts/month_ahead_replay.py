"""Are football goals picks still right when they are made up to a month ahead, and how do the slips of the Accumulator
Builder's "Fill my slip" do? A replay on real matches (ESPN's public scoreboard only, kept in a database file of its own;
the app's data is neither read nor changed).

load       the results of every football competition the app follows, one request per month, and the half-time scores
           from the minutes of the goals
estimates  on every third day, what the goals screener (``leagues.goals.screen_league``) would have said about each match
           of the next 30 days, from the results known on that day
slips      the Builder's list on each of those days with every choice of "Smallest odds per pick", and the first 3, 5 and
           10 legs that "Fill my slip" would have taken (``accumulator.worth`` and ``accumulator.spread``)

The windows overlap (a match is a pick on several days in a row), so the slips are far from independent: their rates swing by
several points. The legs, each counted once, say more. The results are in docs/audit/10_MONTH_AHEAD.md.

Usage: python scripts/month_ahead_replay.py work/month_ahead.db        (the second time without loading again)
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_edge import accumulator as A
from nba_edge.db import get_connection, read_sql
from nba_edge.leagues import LEAGUES, SOCCER, espn, goals, store

MARKETS = [m for m in [*goals.MARKETS, *goals.EXTRA] if not m.startswith("dc")]     # what the Builder's pool offers
CHOICES = ((0, .70), (1.10, .70), (1.25, .70), (1.40, .60), (1.60, .50))            # smallest odds, the slider's place
SIZES = (3, 5, 10)
RESULT = ["home_score", "away_score", *store.ODDS]


# ---------------------------------------------------------------- the results
def _month(job: tuple[str, int, int], local=threading.local()) -> tuple[list[dict], list[tuple]]:  # noqa: B008
    league, year, month = job
    local.s = getattr(local, "s", None) or requests.Session()
    for wait in (1, 3, 5, None):
        try:
            r = local.s.get(espn.BASE.format(path=LEAGUES[league]["espn_path"]), timeout=60,
                            params={"dates": f"{year}{month:02d}", "limit": "500"}, headers={"User-Agent": "nba-edge-ai/0.4"})
            r.raise_for_status()
            break
        except requests.RequestException:
            if wait is None:
                raise
            time.sleep(wait)
    rows, half = [], []
    for ev in r.json().get("events") or []:
        g = espn.parse_event(league, ev)
        if not g or not g["tipoff_utc"]:
            continue
        rows.append(g | {"game_date": str(g["tipoff_utc"])[:10], "season": year})
        scored = [x for x in ev["competitions"][0].get("details") or [] if x.get("scoringPlay") and not x.get("shootout")]
        if g["status"] == "final" and len(scored) == g["home_score"] + g["away_score"]:      # every goal is listed
            first = [str((x.get("team") or {}).get("id")) == str(g["home_id"]) for x in scored
                     if x["clock"]["value"] <= 45 * 60]                                      # "45'+2'" counts as 45
            half.append((league, g["game_id"], sum(first), len(first) - sum(first), "goal minutes"))
    return rows, half


def load(db: Path, first: str, last: str) -> None:
    months = [(p.year, p.month) for p in pd.period_range(first, last, freq="M")]
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(_month, [(lg, y, m) for lg in SOCCER for y, m in months]))
    n = store.upsert_games([r for rows, _ in got for r in rows], db)
    with get_connection(db) as con:
        con.executemany("INSERT OR REPLACE INTO league_halftime VALUES (?,?,?,?,?)", [h for _, half in got for h in half])
    print(f"{n:,} matches of {len(SOCCER)} competitions, {first} to {last}")


# ---------------------------------------------------------------- what the app would have said
def _league(job: tuple[str, Path, list[pd.Timestamp]]) -> pd.DataFrame:
    """Every estimate for one competition. Each match of the 30 days after a day D is added once as a match that starts
    at D, so its rates and form are those known at D: the screener only counts results from before the start."""
    league, db, days = job
    g = store.load_games(league, db)
    g = g[g["status"].isin(["final", "final_et"])]
    t = pd.to_datetime(g["tipoff_utc"], utc=True)
    ahead = [g[(t > d) & (t <= d + pd.Timedelta(days=30)) & (g["status"] == "final")].assign(
        day=d, tipoff_utc=d.strftime("%Y-%m-%dT%H:%MZ"), status="scheduled") for d in days]
    ahead = pd.concat(ahead, ignore_index=True)
    if ahead.empty:
        return pd.DataFrame()
    copies = ahead.assign(game_id=ahead["game_id"] + "|" + ahead["day"].dt.strftime("%Y%m%d"))
    copies[RESULT] = None
    half = read_sql("SELECT * FROM league_halftime WHERE league = ?", (league,), path=db)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "one.db"
        store.upsert_games([*g.to_dict("records"), *copies.to_dict("records")], path)
        with get_connection(path) as con:
            con.executemany("INSERT INTO league_halftime VALUES (?,?,?,?,?)", half.to_numpy().tolist())
        said = goals.screen_league(league, path).set_index("game_id").loc[copies["game_id"]].reset_index()
    first = ahead["game_id"].map(half.set_index("game_id")[["home_ht", "away_ht"]].sum(axis=1))
    won = goals._hits(ahead["home_score"], ahead["away_score"], first) | goals._extra_hits(ahead["home_score"],
                                                                                           ahead["away_score"])
    base = pd.DataFrame({"day": ahead["day"], "sport": "Soccer", "competition": league, "price": np.nan,
                         "match_key": league + ":" + ahead["game_id"],
                         "t": ahead["game_id"].map(pd.Series(t.to_numpy(), g["game_id"]))})
    return pd.concat([base.assign(side=m, prob=said[f"p_{m}"].astype(float), won=won[m].astype(float).where(
        first.notna() | (m != "h1o05"))) for m in MARKETS], ignore_index=True)


def estimates(db: Path, start: str, end: str) -> pd.DataFrame:
    days = list(pd.date_range(start, end, freq="3D", tz="UTC") + pd.Timedelta(hours=12))
    with ProcessPoolExecutor(4) as ex:
        out = pd.concat(ex.map(_league, [(lg, db, days) for lg in SOCCER]), ignore_index=True)
    out = out.dropna(subset=["prob", "won"])
    out["ahead"] = (pd.to_datetime(out["t"], utc=True) - out["day"]).dt.total_seconds() / 86400
    return out.sort_values(["prob", "t"], ascending=[False, True], kind="stable", ignore_index=True)      # as in the pool


# ---------------------------------------------------------------- how it went
def by_distance(e: pd.DataFrame) -> pd.DataFrame:
    """Stated and actual rate of every market, by how far ahead the estimate was made."""
    when = pd.cut(e["ahead"], [0, 1.5, 5, 14, 21, 30], labels=["0-1.5", "1.5-5", "5-14", "14-21", "21-30"])
    r = e.groupby(["side", when], observed=True).agg(estimates=("won", "size"), stated=("prob", "mean"), won=("won", "mean"))
    return (r.assign(off=r["won"] - r["stated"])["off"].unstack() * 100).round(1)


def slips(e: pd.DataFrame, window: int) -> pd.DataFrame:
    """Per choice of the smallest odds: the slips "Fill my slip" would have made, and their different legs, counted once."""
    out = []
    for least, low in CHOICES:
        v = e[(e["ahead"] <= window) & (e["prob"] >= low)]
        v = v[A.worth(v) >= least].drop_duplicates(["day", "match_key"])
        per_day = {n: [] for n in SIZES}
        for _, free in v.groupby("day"):
            free = A.spread(free)
            for n in SIZES:
                if len(free) >= n:
                    per_day[n].append(free.head(n))
        for n in (n for n in SIZES if per_day[n]):
            legs = pd.concat(per_day[n])
            g = legs.groupby("day").agg(won=("won", "min"), stated=("prob", "prod"))
            once = legs.drop_duplicates(["match_key", "side"])
            out.append({"odds": f"{least:.2f}+" if least else "any", "legs": n, "days": len(g), "stated": g["stated"].mean(),
                        "won": g["won"].mean(), "fair odds": (1 / g["stated"]).median(), "different legs": len(once),
                        "leg stated": once["prob"].mean(), "leg won": once["won"].mean(),
                        "picks": ", ".join(f"{m} {x:.0%}" for m, x in legs["side"].value_counts(normalize=True).head(4).items())})
    return pd.DataFrame(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("db", type=Path, help="database file of this replay; loaded from ESPN when it does not exist yet")
    p.add_argument("--start", default="2025-03-01", help="first day of the replay (results from 14 months before are loaded)")
    p.add_argument("--end", default="2026-11-22", help="last day of the replay, at least a month ago")
    a = p.parse_args()
    if not a.db.exists():
        load(a.db, str((pd.Timestamp(a.start) - pd.DateOffset(months=14)).date()),
             str((pd.Timestamp(a.end) + pd.Timedelta(days=30)).date()))
    e = estimates(a.db, a.start, a.end)
    pct = {c: "{:.1%}".format for c in ("stated", "won", "leg stated", "leg won")} | {"fair odds": "{:.2f}".format}
    print(f"\n{len(e):,} estimates on {e['day'].nunique()} days for {e['match_key'].nunique():,} matches\n\n"
          "Won minus stated, in points, by how many days ahead:\n" + by_distance(e).to_string())
    for window in (5, 30):
        print(f"\nSlips from the matches of the next {window} days:\n" + slips(e, window).to_string(index=False, formatters=pct))


if __name__ == "__main__":
    main()
