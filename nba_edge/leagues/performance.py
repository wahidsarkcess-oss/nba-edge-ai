"""Closing-line value and flat-stake returns of other leagues' picks (read-only).

For each settled prediction whose pick had a moneyline price when it was made:
    closing price   the last pregame price kept in ``league_games`` (odds stop updating at tipoff)
    CLV             price at prediction / closing price - 1   (> 0: the pick was made at a better price)
    profit          flat 1 unit: price - 1 when the pick won, -1 when it lost
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nba_edge.db import read_sql


def bets(league: str, db_path: Path | None = None) -> pd.DataFrame:
    p = read_sql("""SELECT p.*, g.ml_home AS close_ml_home, g.ml_away AS close_ml_away, g.ml_draw AS close_ml_draw
                    FROM league_predictions p LEFT JOIN league_games g ON g.league = p.league AND g.game_id = p.game_id
                    WHERE p.league = ? ORDER BY p.tipoff_utc, p.prediction_id""", (league,), path=db_path)
    if p.empty:
        return p
    from nba_edge.leagues.picks import add_pick, price_for
    p = add_pick(p)   # home / away, or home / draw / away for soccer
    p["pick"] = p["pick_label"]
    p["price"] = price_for(p)
    p["close"] = price_for(p, "close_")
    p["clv_pct"] = (p["price"] / p["close"] - 1) * 100
    settled = p["correct"].notna()
    p["profit"] = (p["price"] - 1).where(p["correct"] == 1, -1.0).where(settled & p["price"].notna())
    return p


def summary(league: str, db_path: Path | None = None) -> dict:
    b = bets(league, db_path)
    out = {"bets": 0, "wins": 0, "losses": 0, "profit": 0.0, "roi_pct": None, "clv_bets": 0,
           "avg_clv_pct": None, "beat_close_rate": None}
    if b.empty:
        return out
    graded = b.dropna(subset=["profit"])
    if len(graded):
        w = int((graded["correct"] == 1).sum())
        out.update(bets=len(graded), wins=w, losses=int(len(graded) - w), profit=float(graded["profit"].sum()),
                   roi_pct=float(100 * graded["profit"].mean()))
    clv = b[b["correct"].notna()].dropna(subset=["clv_pct"])
    if len(clv):
        out.update(clv_bets=len(clv), avg_clv_pct=float(clv["clv_pct"].mean()),
                   beat_close_rate=float((clv["clv_pct"] > 0).mean()))
    return out
