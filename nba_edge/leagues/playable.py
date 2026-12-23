"""College picks that can be placed on SportyBet: an Over/Under next to the winner. Read-only.

SportyBet locks the winner's button when one team is almost sure to win, and those games are the app's surest college
picks. Its Over/Under stays open, so every college game with a bookmaker's line also gets an Over/Under pick:

* the side is the app's own: over when its projected total is above the bookmaker's line, under when it is below;
* the line is ``STEP`` points on the safe side of the bookmaker's latest line. SportyBet's list of lines went exactly
  that far when it was seen (Dec 23 2026: from 141.5 around 148.5, and from 156.5 to 170.5 around 163.5). So the
  app's line can be missing when SportyBet's middle line is another one; the nearest is then ``STEP`` points from that;
* the chance is read from the bookmaker's line, because the app's own over/under chances are too high.

Checked on the 6,960 college games with a line from Nov 2025 to Dec 22 2026, each predicted from earlier games only. At
the bookmaker's line the app's side landed 50% of the time (its own chance: 58%). At the safer line it landed 66.6%
(stated 66.2%): in both seasons, for overs and unders, and in one-sided games too. The 12 surest winners of a day with a
price of ``SHORTEST`` or more landed 77%.

Nothing here changes a stored prediction, and no price is stored for these lines, so no value is claimed.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_edge import sportybet_names as N
from nba_edge.db import read_sql
from nba_edge.leagues.picks import add_pick, price_for

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
LEAGUES = ("ncaab",)
STEP = 7              # points
SD_TOTAL = 16.8       # spread of real totals around the bookmaker's line, the same in both seasons
SHORTEST = 1.05       # SportyBet probably locks a winner whose price is lower or missing
MARKET = "Over/Under (incl. overtime)"                      # SportyBet's heading, seen on Dec 23 2026
COLUMNS = ["book", "main_line", "play", "play_prob", "play_won", "play_lean", "win_price", "win_open", "words"]
# words that say little about a team
_VAGUE = {"north", "south", "east", "west", "northern", "southern", "eastern", "western", "central", "state", "saint",
          "college", "university", "tech", "long", "new"}


def add(p: pd.DataFrame, db_path: Path | None = None) -> pd.DataFrame:
    """Prediction rows of one league (the index stays; a missing team name becomes the short one) with what is needed
    to place them:

    book        whose line and prices these are ("DraftKings"); SportyBet's own are not known here
    main_line   the bookmaker's total: the latest one before the game, else the one saved with the prediction
    play        the Over/Under pick as on SportyBet, "Over 141.5"; None without a line
    play_prob   its chance, and ``play_won`` 1 or 0 once the game is over
    play_lean   points between the app's projected total and the bookmaker's: how clear the side is
    win_price   the latest price of the winner pick, and ``win_open``: SportyBet probably has it open
    words       a telling word of the home and of the away team's name, to search for the game"""
    p = add_pick(p)
    if p.empty:
        return p.assign(**{c: pd.Series(dtype=object) for c in COLUMNS})
    names = [p[f"{s}_name"].fillna(p[f"{s}_abbr"]) for s in ("home", "away")]
    league = p["league"].iloc[0]
    g = read_sql("SELECT game_id, home_name, total_line, ml_home, ml_away, odds_provider FROM league_games "
                 "WHERE league = ?", (league,), path=db_path).set_index("game_id")
    book = [x if isinstance(x, str) else y if isinstance(y, str) else "the bookmaker"
            for x, y in zip(p["game_id"].map(g["odds_provider"]), p["odds_provider"])]
    now = {f"now_{c}": p["game_id"].map(g[c]).astype(float) for c in ("total_line", "ml_home", "ml_away")}
    saved = p["total_line"].astype(float)
    main = now["now_total_line"].fillna(saved)
    # the side is taken at the saved line, so it does not turn round when the bookmaker's line moves
    lean = p["pred_total"].astype(float) - saved.fillna(main)
    over, has = lean > 0, main.notna() & lean.notna() & (lean != 0)
    line = pd.Series(np.where(over, np.floor(main - STEP) + 0.5, np.ceil(main + STEP) - 0.5), index=p.index)
    total = p["home_score"].astype(float) + p["away_score"].astype(float)
    price = price_for(p.assign(**now), "now_").astype(float).fillna(price_for(p).astype(float))
    uses = Counter(w for name in {*g["home_name"], *names[0], *names[1]} for w in set(_split(name)))
    return p.assign(
        home_name=names[0], away_name=names[1], book=book, main_line=main, play_lean=lean.abs().where(has),
        play=[f"{'Over' if o else 'Under'} {x:g}" if h else None for o, x, h in zip(over, line, has)],
        play_prob=pd.Series(norm.cdf((main - line).abs() / SD_TOTAL), index=p.index).where(has),
        play_won=((total > line) == over).astype(float).where(has & total.notna()),
        win_price=price, win_open=price >= SHORTEST,
        words=[tuple(dict.fromkeys(_word(t, uses) for t in pair)) for pair in zip(*names)])


def _split(name) -> list[str]:
    return re.findall(r"[^\W\d_]{3,}", N.plain(name).lower()) if isinstance(name, str) else []


def _word(name, uses: Counter) -> str:
    """What to type to find a team: the first longer word that at most three teams share ("Auburn Tigers": Auburn),
    else the rarest word ("LSU Tigers": LSU), else the whole name."""
    words = [w for w in _split(name) if w not in _VAGUE]
    best = next((w for w in words if len(w) > 3 and uses[w] <= 3), None) or min(words, key=uses.__getitem__, default=None)
    m = re.search(best, N.plain(name), re.IGNORECASE) if best else None
    return m[0] if m else str(name)


def directions(r: dict) -> str:
    """'On SportyBet: search "Auburn" or "Lehigh", then Over/Under (incl. overtime), then Over 141.5.'"""
    return N.find(r["league"], f"{r['home_name']} vs {r['away_name']}", MARKET, r["play"], words=r["words"])


def tally(p: pd.DataFrame) -> dict:
    """{"picks", "graded", "wins", "losses", "hit_rate"} of the Over/Under picks in a table from ``add``."""
    won = p["play_won"].dropna()
    return {"picks": int(p["play"].notna().sum()), "graded": len(won), "wins": int(won.sum()),
            "losses": int(len(won) - won.sum()), "hit_rate": float(won.mean()) if len(won) else None}


def shut(pool: pd.DataFrame, db_path: Path | None = None) -> pd.Series:
    """Which selections of ``accumulator.pool`` are college winners that SportyBet probably locks (True / False)."""
    out = pd.Series(False, index=pool.index)
    if not {"match_key", "side"} <= set(pool):
        return out
    for league in LEAGUES:
        mine = pool["match_key"].astype(str).str.startswith(f"{league}:") & pool["side"].isin(["home", "away"])
        if not mine.any():
            continue
        g = read_sql("SELECT game_id, ml_home, ml_away FROM league_games WHERE league = ?", (league,),
                     path=db_path).set_index("game_id")
        for i, r in pool[mine].iterrows():
            gid = str(r["match_key"]).partition(":")[2]
            now = g.at[gid, f"ml_{r['side']}"] if gid in g.index else None
            price = r["price"] if pd.isna(now) else now
            out[i] = pd.isna(price) or float(price) < SHORTEST
    return out
