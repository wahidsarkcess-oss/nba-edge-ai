"""Is the model calibrated for a market? Judged only on settled selections from BEFORE the date in question.

One row per settled game x market (two-way markets: the home / over side only, so a game is not counted twice;
1X2: all three outcomes), holding the model's chance of winning given no push and whether it won. Pushes are left
out. Status:
  ok        at least ``min_calibration_rows`` rows and expected calibration error (10 bins) <= ``max_ece``
  poor      enough rows, error above the limit
  unknown   too few rows to judge
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_edge.market_intel import config
from nba_edge.ml.reliability import ece


def _ll(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def status_of(p, y, q=None) -> dict:
    """Calibration of the model's probabilities ``p`` against outcomes ``y``; with the market's fair probabilities
    ``q`` on the same rows (NaN where there was none), also whether the model has out-scored the market."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    n = int(len(p))
    out = {"n": n, "ece": None, "bias_pp": None, "status": "unknown", "min_rows": config.min_calibration_rows(),
           "max_ece": config.max_ece(), "market_n": 0, "logloss_model": None, "logloss_market": None,
           "beats_market": False}
    if n == 0:
        return out
    out["ece"] = float(ece(y, p, bins=10))
    out["bias_pp"] = float((p.mean() - y.mean()) * 100)
    if n >= out["min_rows"]:
        out["status"] = "ok" if out["ece"] <= out["max_ece"] else "poor"
    if q is not None:
        q = np.asarray(q, float)
        m = ~np.isnan(q)
        out["market_n"] = int(m.sum())
        if m.any():
            out["logloss_model"], out["logloss_market"] = _ll(p[m], y[m]), _ll(q[m], y[m])
            out["beats_market"] = bool(out["market_n"] >= out["min_rows"]
                                       and out["logloss_model"] < out["logloss_market"])
    return out


def table(rows: pd.DataFrame, before=None) -> dict:
    """{(sport, market): status dict} from calibration rows (columns sport, market, game_date, p, y)."""
    if rows is None or rows.empty:
        return {}
    r = rows if before is None else rows[rows["game_date"].astype(str) < str(before)[:10]]
    return {k: status_of(g["p"], g["y"], g["q"] if "q" in g else None) for k, g in r.groupby(["sport", "market"])}


def for_market(cal: dict, sport: str, market: str) -> dict:
    """Calibration status of a market. Football markets read from the 1X2 grid (double chance, draw no bet, Asian
    handicap) are judged by the 1X2's calibration."""
    if (sport, market) in cal:
        return cal[(sport, market)]
    if sport == "football" and market in ("double_chance", "dnb", "asian_handicap"):
        return cal.get(("football", "h2h3"), {"status": "unknown", "n": 0, "ece": None})
    return {"status": "unknown", "n": 0, "ece": None}
