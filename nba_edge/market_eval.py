"""Sport-specific market evaluation (upgrade part 5): how well the model's probabilities did, market by market.

NBA and football are evaluated separately, each with its own model (the NBA score distributions and live-adjusted
win chance; the football score grid). No probability, calibration or result is ever shared between the two sports.

Rows come from part 4's settled history (``market_intel.engine.settled_history``): one settled row per game and
market, holding the model's chance of winning given no push, the result, and the market's fair chance where a free
price existed at decision time. Markets with no free price (NBA team totals, football double chance, both teams to
score, Asian handicap) are still evaluated against results, from the model alone; they get no market comparison and
no profit figure, because no price was stored. Nothing is invented for them.

  NBA:       moneyline, spread, game total, home and away team totals
  football:  1X2, double chance, over/under goals (ESPN's posted line), both teams to score, Asian handicap
             (home side at -1, -0.25, 0, +0.25 and +1; quarter and whole lines settle with half stakes and pushes)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.market_intel import catalog
from nba_edge.market_intel.evaluate import conditional_win, model_shares
from nba_edge.market_intel.settlement import settle

AH_LINES = (-1.0, -0.25, 0.0, 0.25, 1.0)
ROW_COLS = ["sport", "market", "line", "game_id", "game_date", "p", "y", "q", "group"]
MARKET_ORDER = [("nba", "moneyline"), ("nba", "spread"), ("nba", "total"), ("nba", "team_total_home"),
                ("nba", "team_total_away"), ("football", "h2h3"), ("football", "double_chance"),
                ("football", "goals_total"), ("football", "btts"), ("football", "asian_handicap")]


def _won(result: str) -> float | None:
    if result in ("won", "half won"):
        return 1.0
    if result in ("lost", "half lost"):
        return 0.0
    return None   # push: left out


def _grade_rows(sport: str, market: str, selection: str, line, shares, home: float, away: float, gid, date,
                group=None) -> dict | None:
    p = conditional_win(shares)
    if p is None:
        return None
    y = _won(settle(market, selection, line, 2.0, home, away)["result"])
    if y is None:
        return None
    return {"sport": sport, "market": market, "line": line, "game_id": gid, "game_date": date, "p": p, "y": y,
            "q": np.nan, "group": group}


def evaluation_rows(hist: dict) -> pd.DataFrame:
    """Settled rows per sport and market from ``settled_history`` output (read-only)."""
    from nba_edge.market_intel import nba as nba_mi
    base = hist["cal_rows"].copy()
    base["line"] = np.nan
    base["group"] = None
    if len(base):
        base.loc[base["market"] == "h2h3", "group"] = base.loc[base["market"] == "h2h3", "game_id"]
    rows = []
    # NBA team totals: model only, at the half point nearest each projection (as the part 4 page does)
    for r in hist["nba_settled"].to_dict(orient="records") if len(hist["nba_settled"]) else []:
        model = nba_mi.model_inputs(r, hist["p_adj"].get(int(r["prediction_id"])))
        hs, as_ = float(r["actual_home_pts"]), float(r["actual_away_pts"])
        for c in nba_mi.team_total_rows(r, model):
            if c["selection"] != "over":
                continue
            g = _grade_rows("nba", c["market"], "over", c["line"], c["shares"], hs, as_, r["game_id"],
                            str(r["game_date"])[:10])
            if g:
                rows.append(g)
    # football: double chance, both teams to score, Asian handicap (model only; no free price)
    fb = hist["fb_settled"]
    models = hist["fb_models"]
    for r in fb.to_dict(orient="records") if len(fb) else []:
        m = models.get(int(r["prediction_id"]))
        if not m:
            continue
        hs, as_ = float(r["home_score"]), float(r["away_score"])
        gid, date = r["game_id"], str(r["game_date"])[:10]
        for sel in ("1X", "X2", "12"):
            g = _grade_rows("football", "double_chance", sel, None, model_shares("football", "double_chance", sel,
                                                                               None, m), hs, as_, gid, date, gid)
            if g:
                rows.append(g)
        g = _grade_rows("football", "btts", "yes", None, model_shares("football", "btts", "yes", None, m), hs, as_,
                        gid, date)
        if g:
            rows.append(g)
        for line in AH_LINES:
            g = _grade_rows("football", "asian_handicap", "home", line,
                            model_shares("football", "asian_handicap", "home", line, m), hs, as_, gid, date)
            if g:
                rows.append(g)
    extra = pd.DataFrame(rows, columns=ROW_COLS)
    parts = [x for x in (base.reindex(columns=ROW_COLS), extra) if len(x)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ROW_COLS)


def _ll(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def metrics(g: pd.DataFrame) -> dict:
    """Model metrics on one market's rows: games, accuracy of the more likely side (1X2 and double chance: the
    most likely outcome of the game), Brier score, log loss, calibration error, average bias, and the market's
    scores on the rows where a fair price existed."""
    from nba_edge.market_intel import config
    from nba_edge.ml.reliability import ece
    p, y = g["p"].to_numpy(float), g["y"].to_numpy(float)
    n = len(p)
    if g["group"].notna().any():
        top = g.loc[g.groupby("group")["p"].idxmax()]
        acc, games = float(top["y"].mean()), int(g["group"].nunique())
    else:
        acc, games = float(np.mean((p >= 0.5) == (y == 1))), int(g["game_id"].nunique())
    e = float(ece(y, p, bins=10))
    out = {"games": games, "rows": n, "accuracy": acc, "brier": float(np.mean((p - y) ** 2)), "logloss": _ll(p, y),
           "ece": e, "bias_pp": float((p.mean() - y.mean()) * 100),
           "calibration": "too few" if n < config.min_calibration_rows() else ("ok" if e <= config.max_ece() else "poor"),
           "market_rows": 0, "brier_market": None, "logloss_market": None, "model_beats_market": None}
    q = g["q"].to_numpy(float)
    m = ~np.isnan(q)
    if m.any():
        out["market_rows"] = int(m.sum())
        out["brier_market"] = float(np.mean((q[m] - y[m]) ** 2))
        out["logloss_market"] = _ll(q[m], y[m])
        out["model_beats_market"] = _ll(p[m], y[m]) < out["logloss_market"]
    return out


def evaluate(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per sport and market (and Asian handicap line). Each sport is scored on its own rows only."""
    out = []
    for sport, market in MARKET_ORDER:
        g = rows[(rows["sport"] == sport) & (rows["market"] == market)]
        spec = catalog.MARKETS.get((sport, market), {})
        free = "yes" if spec.get("price_source") else "no"
        label = catalog.label(sport, market)
        if market == "asian_handicap":
            for line in AH_LINES:
                gl = g[np.isclose(g["line"].astype(float), line)]
                out.append({"sport": "NBA" if sport == "nba" else "Football", "market": f"{label} home {line:+g}",
                            "free_price": free, **(metrics(gl) if len(gl) else {"games": 0})})
            continue
        out.append({"sport": "NBA" if sport == "nba" else "Football", "market": label, "free_price": free,
                    **(metrics(g) if len(g) else {"games": 0})})
    return pd.DataFrame(out)


def run(db_path: Path | None = None, now=None, history: dict | None = None) -> pd.DataFrame:
    """``history``: an ``engine.settled_history`` result to reuse (the Market Intelligence page shares one)."""
    from nba_edge.market_intel.engine import settled_history
    return evaluate(evaluation_rows(history or settled_history(db_path, now=now)))


def fmt(x, pattern="{:.3f}") -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else pattern.format(x)
