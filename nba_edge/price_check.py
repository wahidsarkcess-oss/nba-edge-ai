"""Price Check: is the price a bookmaker offers you good, fair or one to skip? Read-only.

The fair chance comes from stored bookmaker odds with the margin removed, not from the app's model. On settled games
(checked Dec 22 2026) the bookmakers' line was more accurate than the model in every market tried, and mixing the
model in never helped: NBA totals (191 games), NBA margins (230), football goals (590), football results (581).

* NBA winner: the median margin-free chance over bookmakers (``combined_chance.market_home``).
* NBA total and handicap: the median centre implied by each bookmaker's main line, spread out with the size of real
  misses around those lines (``SD_TOTAL``, ``SD_MARGIN``), read as whole points so a whole-number line can push.
* Football result and double chance: the stored 1X2 price with its margin removed.
* Football goals: the average number of goals implied by the stored over/under price (Poisson), read at any line.

Value = what one unit returns on average, minus the unit: odds x chance + push chance - 1. Verdicts:
good from ``GOOD`` up, skip from -``GOOD`` down, fair in between, and "check" above ``TOO_GOOD``, where a wrong line, an
old price or late team news is more likely than a gift.
"""

from __future__ import annotations

import math
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, poisson

from nba_edge.db import read_sql

SD_TOTAL, SD_MARGIN = 18.0, 13.25     # spread of real results around the bookmakers' lines, Nov-Dec 2026
GOOD, TOO_GOOD = 0.03, 0.10
STALE_HOURS = 12.0                    # older stored odds than this get a warning
MAX_ODDS_HOURS = 48.0                 # and older than this are not used at all
GOAL_LINES = (0.5, 1.5, 2.5, 3.5, 4.5, 5.5)
VERDICTS = {
    "good": "Good price", "fair": "Fair price", "skip": "Skip", "check": "Too good: check it first",
}


# ---------------------------------------------------------------- upcoming games with stored odds
def nba_games(now, hours: float = 96, db_path: Path | None = None) -> pd.DataFrame:
    """Upcoming NBA games with odds: game_id, t, home, away, p_home, total_mu, margin_mu, odds_at."""
    cols = ["game_id", "t", "home", "away", "p_home", "total_mu", "margin_mu", "odds_at"]
    f = read_sql("SELECT game_id, tipoff_utc, home_team, away_team FROM fixtures WHERE status = 'scheduled' "
                 "AND tipoff_utc IS NOT NULL", path=db_path)
    if f.empty:
        return pd.DataFrame(columns=cols)
    f["t"] = pd.to_datetime(f["tipoff_utc"], utc=True, errors="coerce")
    f = _soon(f, now, hours)
    if f.empty:
        return pd.DataFrame(columns=cols)
    from nba_edge.combined_chance import market_home
    from nba_edge.teams import full_name
    ids = list(f["game_id"].astype(str))
    winner = market_home(ids, db_path)
    q = read_sql("SELECT q.game_id, q.bookmaker, q.snapshot_id, q.market_key, q.selection, q.line, q.decimal_odds, "
                 "q.captured_at_utc FROM market_quotes q JOIN odds_snapshots s ON s.snapshot_id = q.snapshot_id "
                 f"WHERE s.pre_tipoff = 1 AND q.game_id IN ({','.join('?' * len(ids))}) "
                 "ORDER BY q.captured_at_utc, q.snapshot_id", tuple(ids), path=db_path)
    q["at"] = pd.to_datetime(q["captured_at_utc"], utc=True, format="mixed")
    rows = []
    for g in f.sort_values("t").to_dict(orient="records"):
        d = q[q["game_id"] == g["game_id"]]
        if d.empty or _too_old(d["at"].max(), now):
            continue
        rows.append({"game_id": g["game_id"], "t": g["t"], "home": full_name(g["home_team"]),
                     "away": full_name(g["away_team"]), "p_home": winner.get(str(g["game_id"])),
                     "total_mu": _centre(d[d["market_key"] == "total"], "over", "under", SD_TOTAL),
                     "margin_mu": _centre(d[d["market_key"] == "spread"], "home", "away", SD_MARGIN),
                     "odds_at": d["at"].max()})
    return pd.DataFrame(rows, columns=cols)


def _centre(q: pd.DataFrame, first: str, second: str, sd: float) -> float | None:
    """Median over bookmakers of the total (or home margin) their latest main line and prices point to."""
    out, books = [], {}
    for book, *quote in zip(*(q[c] for c in ("bookmaker", "snapshot_id", "selection", "line", "decimal_odds"))):
        books.setdefault(book, []).append(quote)
    for book, quotes in books.items():
        last = {selection: (line, odds) for snap, selection, line, odds in quotes if snap == quotes[-1][0]}
        if pd.isna(book) or not {first, second} <= set(last):
            continue
        a, b, line = float(last[first][1]), float(last[second][1]), float(last[first][0])
        if not (a > 1 and b > 1 and math.isfinite(line)):
            continue
        p = (1 / a) / (1 / a + 1 / b)
        out.append((line if first == "over" else -line) + sd * float(norm.ppf(p)))
    return float(median(out)) if out else None


def total_centres(tips: dict, now=None, db_path: Path | None = None) -> dict[str, float]:
    """{game_id: total the bookmakers' last pre-game lines point to} for ``tips`` = {game_id: tip-off}. Lines more
    than ``MAX_ODDS_HOURS`` older than the tip-off (or than now, for a game still to come) are not used."""
    q = read_sql("SELECT q.game_id, q.bookmaker, q.snapshot_id, q.selection, q.line, q.decimal_odds, q.captured_at_utc "
                 "FROM market_quotes q JOIN odds_snapshots s ON s.snapshot_id = q.snapshot_id "
                 "WHERE s.pre_tipoff = 1 AND q.market_key = 'total' ORDER BY q.captured_at_utc, q.snapshot_id", path=db_path)
    if q.empty:
        return {}
    q["at"] = pd.to_datetime(q["captured_at_utc"], utc=True, format="mixed")
    now, out = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now), {}
    for gid, d in q.groupby("game_id"):
        if gid not in tips or _too_old(d["at"].max(), min(now, tips[gid])):
            continue
        mu = _centre(d, "over", "under", SD_TOTAL)
        if mu is not None:
            out[gid] = mu
    return out


def football_games(now, hours: float = 168, db_path: Path | None = None) -> pd.DataFrame:
    """Upcoming football matches with odds: league, game_id, t, home, away, p_home, p_draw, p_away, goals, odds_at."""
    from nba_edge.terminal import soccer_leagues
    cols = ["league", "game_id", "t", "home", "away", "p_home", "p_draw", "p_away", "goals", "odds_at"]
    lg = soccer_leagues()
    f = read_sql("SELECT league, game_id, tipoff_utc, home_name, away_name, ml_home, ml_draw, ml_away, total_line, "
                 f"total_over, total_under, updated_at FROM league_games WHERE league IN ({','.join('?' * len(lg))}) "
                 "AND status = 'scheduled' AND tipoff_utc IS NOT NULL", tuple(lg), path=db_path)
    if f.empty:
        return pd.DataFrame(columns=cols)
    f["t"] = pd.to_datetime(f["tipoff_utc"], utc=True, errors="coerce")
    rows = []
    for g in _soon(f, now, hours).sort_values("t", kind="stable").to_dict(orient="records"):
        at = pd.to_datetime(g["updated_at"], utc=True, errors="coerce")
        if _too_old(at, now):
            continue
        res = _fair([g["ml_home"], g["ml_draw"], g["ml_away"]])
        goals = goals_mean(g["total_line"], g["total_over"], g["total_under"])
        if res is None and goals is None:
            continue
        h, d, a = res or (None, None, None)
        rows.append({"league": g["league"], "game_id": str(g["game_id"]), "t": g["t"], "home": g["home_name"],
                     "away": g["away_name"], "p_home": h, "p_draw": d, "p_away": a, "goals": goals,
                     "odds_at": at})
    return pd.DataFrame(rows, columns=cols)


def _soon(f: pd.DataFrame, now, hours: float) -> pd.DataFrame:
    now = pd.Timestamp(now)
    return f[(f["t"] > now) & (f["t"] <= now + pd.Timedelta(hours=hours))]


def _too_old(at, now) -> bool:
    return pd.isna(at) or pd.Timestamp(now) - at > pd.Timedelta(hours=MAX_ODDS_HOURS)


def _fair(odds: list) -> tuple[float, ...] | None:
    """Margin-free chances of a complete market; None when a price is missing or impossible."""
    v = [float(o) if o is not None and pd.notna(o) else 0.0 for o in odds]
    if any(not math.isfinite(o) or o <= 1 for o in v):
        return None
    s = sum(1 / o for o in v)
    return tuple(1 / o / s for o in v)


# football results by the parts of the full-time market that they cover, under the pool's names
RESULT_PARTS = {"home": ("home",), "away": ("away",), "dc1x": ("home", "draw"), "dc12": ("home", "away"), "dcx2": ("draw", "away")}


def least_odds(ml_home, ml_draw, ml_away) -> dict[str, float]:
    """{side: the lowest odds to take} of one football match for home, away and double chance: 1 / the bookmaker's chance without
    its cut, rounded up to two decimals. All three prices must be numbers above 1; without them the answer is empty. The app's own
    chance has no part in it: on past matches a price that beat only that was a bad sign (-7.7 per 100 staked, the others -5.2),
    while one that beat other bookmakers without their cut came out near break-even or better."""
    from nba_edge.market_intel.fair import market_fair
    sides = ("home", "draw", "away")
    prices = dict(zip(sides, pd.to_numeric(pd.Series([ml_home, ml_draw, ml_away], dtype=object), errors="coerce").astype(float)))
    if not all(math.isfinite(x) and x > 1 for x in prices.values()):
        return {}
    fair = market_fair(prices, sides, method="power")["fair"]
    # the inner rounding takes away the computer's own tiny errors: a chance of exactly 80% is 1.25 and not 1.26
    return {side: math.ceil(round(100 / sum(fair[x] for x in parts), 6)) / 100 for side, parts in RESULT_PARTS.items()}


def goals_mean(line, over, under) -> float | None:
    """Average goals implied by an over/under price at a half or whole line (quarter lines are not read)."""
    fair = _fair([over, under])
    if fair is None or line is None or pd.isna(line) or float(line) <= 0 or float(line) * 2 % 1:
        return None

    def gap(mean):
        win, push = _goals(mean, float(line), "over")
        return win / (1 - push) - fair[0]
    try:
        return float(brentq(gap, 0.05, 12.0))
    except ValueError:
        return None


# ---------------------------------------------------------------- chances: (win, push)
def _goals(mean: float, line: float, side: str) -> tuple[float, float]:
    push = float(poisson.pmf(int(line), mean)) if float(line).is_integer() else 0.0
    over = float(poisson.sf(math.floor(line), mean))
    return (over, push) if side == "over" else (1 - over - push, push)


def _points(mu: float, sd: float, line: float, side: str, no_draw: bool = False) -> tuple[float, float]:
    from nba_edge.market_intel.distributions import discrete_normal
    k, p = discrete_normal(mu, sd, exclude_zero=no_draw)
    push = float(p[k == line].sum())
    over = float(p[k > line].sum())
    return (over, push) if side == "over" else (1 - over - push, push)


def markets(sport: str, g: dict) -> dict[str, dict[str, str]]:
    """{market: {selection key: label}} that can be checked for this game (only markets with stored odds)."""
    home, away, has = g["home"], g["away"], lambda k: g.get(k) is not None and pd.notna(g.get(k))
    out = {}
    if sport == "NBA":
        if has("p_home"):
            out["Winner"] = {"home": home, "away": away}
        if has("total_mu"):
            out["Total points"] = {"over": "Over", "under": "Under"}
        if has("margin_mu"):
            out["Handicap"] = {"home": home, "away": away}
        return out
    if has("goals"):
        out["Goals over/under"] = {"over": "Over", "under": "Under"}
    if has("p_home"):
        out["Match result"] = {"home": home, "draw": "Draw", "away": away}
        out["Double chance"] = {"home_draw": f"{home} or draw", "home_away": f"{home} or {away}",
                                "draw_away": f"Draw or {away}"}
    return out


def default_line(market: str, g: dict, selection: str = "home") -> float | None:
    """The half-point line nearest to the middle, as a starting value for the page."""
    if market == "Total points":
        return math.floor(g["total_mu"]) + 0.5
    if market == "Handicap":
        home = -(math.floor(g["margin_mu"]) + 0.5)
        return home if selection == "home" else -home
    return 2.5 if market == "Goals over/under" else None


def chance(market: str, g: dict, selection: str, line: float | None = None) -> tuple[float, float]:
    """(win, push) chance of one selection. A handicap ``line`` belongs to the selected team (-5.5 = gives 5.5)."""
    if market == "Winner":
        return (g["p_home"] if selection == "home" else 1 - g["p_home"]), 0.0
    if market in ("Match result", "Double chance"):
        return sum(g[f"p_{s}"] for s in selection.split("_")), 0.0
    if line is None or float(line) * 2 % 1:
        raise ValueError("choose a line that ends in .5 or .0")
    if market == "Goals over/under":
        return _goals(g["goals"], float(line), selection)
    if market == "Total points":
        return _points(g["total_mu"], SD_TOTAL, float(line), selection)
    if market == "Handicap":   # the team covers when its margin beats -line
        mu = g["margin_mu"] if selection == "home" else -g["margin_mu"]
        return _points(mu, SD_MARGIN, -float(line), "over", no_draw=True)
    raise ValueError(f"unknown market {market!r}")


# ---------------------------------------------------------------- the verdict
_IN_POOL = {("Goals over/under", side, line): f"{side[0]}{line * 10:02.0f}"
            for side, lines in (("over", (0.5, 1.5, 2.5)), ("under", (3.5, 4.5, 5.5))) for line in lines}
_IN_POOL |= {("Match result", s, None): s for s in ("home", "draw", "away")}
_IN_POOL |= {("Double chance", "home_draw", None): "dc1x", ("Double chance", "home_away", None): "dc12",
             ("Double chance", "draw_away", None): "dcx2"}


def pool_pick(sport: str, g: dict, market: str, selection: str, line: float | None = None) -> list[tuple[str, str]]:
    """The same selection among the app's own predictions (``accumulator.pool``), as (key, side) in a list; an empty list if the
    app makes none of that kind: NBA totals and handicaps, and other goal lines."""
    if sport == "NBA":
        return [(f"nba:{g['game_id']}:pick", selection)] if market == "Winner" else []
    side = _IN_POOL.get((market, selection, line))
    return [(f"{g['league']}:{g['game_id']}:{side}", side)] if side else []


def odds_for(win: float, push: float = 0.0, value: float = 0.0) -> float:
    """Decimal odds that give this value (0 = break-even)."""
    return (1 + value - push) / win


def check(win: float, push: float, odds: float) -> dict:
    """{verdict, value, fair_odds, good_odds} for the price offered."""
    odds = float(odds)
    if not math.isfinite(odds) or odds <= 1:
        raise ValueError("odds must be above 1.00")
    value = round(odds * win + push - 1, 9)   # no verdict may hang on float noise (2.20 at 50 % is exactly +10 %)
    v = "check" if value > TOO_GOOD else "good" if value >= GOOD else "skip" if value <= -GOOD else "fair"
    return {"verdict": v, "value": value, "fair_odds": odds_for(win, push), "good_odds": odds_for(win, push, GOOD)}


def price_list(sport: str, g: dict) -> pd.DataFrame:
    """Every common line of a game with its chance, break-even odds and the lowest good odds."""
    rows = []
    for market, sels in markets(sport, g).items():
        lines: tuple = (None,)
        if market == "Goals over/under":
            lines = GOAL_LINES
        elif market == "Total points":
            lines = tuple(default_line(market, g) + d for d in np.arange(-20, 21, 5))
        for key, name in sels.items():
            if market == "Handicap":
                lines = tuple(default_line(market, g, key) + d for d in (-6, -3, 0, 3, 6))
            for ln in lines:
                win, push = chance(market, g, key, ln)
                if win < 0.02:
                    continue
                shown = "" if ln is None else f" {ln:+g}" if market == "Handicap" else f" {ln:g}"
                rows.append({"market": market, "pick": name + shown, "chance": win, "fair_odds": odds_for(win, push),
                             "good_odds": math.ceil(odds_for(win, push, GOOD) * 100 - 1e-9) / 100})
    return pd.DataFrame(rows, columns=["market", "pick", "chance", "fair_odds", "good_odds"])
