"""Top-edge tracker: each day's single largest moneyline edge, tracked as an experiment - not a recommendation.

Rule (one pick per US game date, fixed in advance so the record cannot be cherry-picked):
  * the model's own pick in each game (the side it favours), from the earliest prediction of the game,
  * at the best decision-time price - the latest price confirmed at or before the prediction
    (``bankroll.select_bets(ev, "lean")``, the same time-aligned rules as ROI & CLV),
  * edge = model probability - that bookmaker's no-vig probability, in percentage points,
  * the day's top edge is the game with the largest edge, if it is at least ``min_edge_pp()`` points.
Settled top edges are scored at 1 unit at the decision price, with closing-line value where a closing price exists.

The tracker stays a personal, labelled experiment until it has earned more: ``PROMOTE_DAYS`` settled days, a
profit, and beating the closing price more often than not. Read-only.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from nba_edge.markets import bankroll as B
from nba_edge.markets import evidence as E

DEFAULT_MIN_EDGE_PP = 3.0
PROMOTE_DAYS = 100


def min_edge_pp() -> float:
    """NBA_EDGE_TOP_EDGE_PP (default 3, the same bar as the 🔥 value mark)."""
    try:
        return max(0.0, float(os.environ.get("NBA_EDGE_TOP_EDGE_PP", "") or DEFAULT_MIN_EDGE_PP))
    except ValueError:
        return DEFAULT_MIN_EDGE_PP


def top_edges(ev: dict | None = None, db_path: Path | None = None, min_edge: float | None = None) -> pd.DataFrame:
    """One row per game date: the day's largest edge (if >= ``min_edge``), with ``profit`` once settled."""
    ev = ev or E.build_evidence(db_path)
    bets = B.select_bets(ev, "lean")
    if bets.empty:
        return bets.assign(profit=pd.Series(dtype=float))
    bets = bets.assign(edge_pp=bets["edge_pp"].astype(float))
    bar = min_edge_pp() if min_edge is None else min_edge
    top = (bets[bets["edge_pp"] >= bar].sort_values(["edge_pp", "tipoff_utc"], ascending=[False, True])
           .drop_duplicates("game_date").sort_values("game_date").reset_index(drop=True))
    won = pd.to_numeric(top["won"], errors="coerce")
    top["profit"] = (top["decision_odds"].astype(float) - 1).where(won == 1, -1.0).where(top["settled"].astype(bool))
    return top


def summary(top: pd.DataFrame) -> dict:
    s = top[top["settled"].astype(bool)] if len(top) else top
    wins = int(pd.to_numeric(s["won"], errors="coerce").sum()) if len(s) else 0
    units = float(s["profit"].sum()) if len(s) else 0.0
    clv = s[s["beat_close"].notna()] if len(s) else s
    beat = int(clv["beat_close"].astype(bool).sum()) if len(clv) else 0
    promoted = len(s) >= PROMOTE_DAYS and units > 0 and len(clv) > 0 and beat / len(clv) > 0.5
    return {"days": int(len(top)), "settled": int(len(s)), "wins": wins, "losses": int(len(s)) - wins,
            "units": units, "roi_pct": units / len(s) * 100 if len(s) else None,
            "clv_n": int(len(clv)), "beat_close": beat, "promoted": bool(promoted)}


def for_day(top: pd.DataFrame, day: str) -> dict | None:
    row = top[top["game_date"] == day] if len(top) else top
    return None if row.empty else row.iloc[0].to_dict()


def phone_line(day: str, db_path: Path | None = None) -> str | None:
    """The picks message's one-line tracker note for ``day`` (None when there is no top edge that day)."""
    top = top_edges(db_path=db_path)
    t = for_day(top, day)
    if t is None:
        return None
    s = summary(top)
    record = (f"top-edge picks so far {s['wins']}-{s['losses']}, {s['units']:+.2f} units"
              if s["settled"] else "no settled top-edge picks yet")
    return (f"_🧪 Top edge today (tracked experiment, not a recommendation): **{t['team']}** "
            f"+{t['edge_pp']:.1f} pts at {float(t['decision_odds']):.2f} · {record}._")
